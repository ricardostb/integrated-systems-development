import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import io.javalin.Javalin;
import io.javalin.http.Context;
import io.javalin.http.UploadedFile;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.concurrent.*;

public class Main {
    
    // Configuration
    private static final int MAX_WORKERS = 4;
    private static final String OUTPUTS_DIR = "outputs";
    private static final String MODELS_DIR = "../models";
    private static final String RESULTS_JSON = OUTPUTS_DIR + "/JAVARESULTS.json";
    
    // Algorithm parameters
    private static final double TOLERANCE = 1e-4;
    private static final int MAX_ITERATIONS = 10;
    private static final double MIN_THRESHOLD = 1e-12;
    private static final double BREAKDOWN_THRESHOLD = 1e-16;
    
    // Global state
    private static final Map<String, INDArray> H_MODELS = new ConcurrentHashMap<>();
    private static final BlockingQueue<Task> TASK_QUEUE = new LinkedBlockingQueue<>();
    private static final ExecutorService executor = Executors.newFixedThreadPool(MAX_WORKERS);
    private static volatile boolean running = true;
    private static int currentRunningTasks = 0;
    private static final Object tasksLock = new Object();
    private static final Gson gson = new GsonBuilder().setPrettyPrinting().create();
    
    public static void main(String[] args) {
        // Create output directory
        new File(OUTPUTS_DIR).mkdirs();
        
        // Start worker threads
        startWorkers();
        
        // Create Javalin app
        Javalin app = Javalin.create(config -> {
            config.http.maxRequestSize = 100_000_000L; // 100MB
        }).start(7001);
        
        // POST /request endpoint
        app.post("/request", Main::handleRequest);
        
        // GET /status endpoint
        app.get("/status", Main::handleStatus);
        
        System.out.println("Java backend started on port 7001 with " + MAX_WORKERS + " worker threads");
        
        // Shutdown hook
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            System.out.println("Shutting down...");
            running = false;
            executor.shutdown();
            try {
                if (!executor.awaitTermination(5, TimeUnit.SECONDS)) {
                    executor.shutdownNow();
                }
            } catch (InterruptedException e) {
                executor.shutdownNow();
            }
            app.stop();
            System.out.println("Shutdown complete");
        }));
    }
    
    // Task class
    static class Task {
        String creator;
        INDArray signal;
        String model;
        String algorithm;
        double requestTime;
        int requestId;
        double startTime;
        double endTime;
        int iterations;
        
        Task(String creator, INDArray signal, String model, String algorithm, double requestTime, int requestId) {
            this.creator = creator;
            this.signal = signal;
            this.model = model;
            this.algorithm = algorithm;
            this.requestTime = requestTime;
            this.requestId = requestId;
            this.startTime = 0.0;
            this.endTime = 0.0;
            this.iterations = 0;
        }
    }
    
    // Model loading
    private static INDArray loadHModel(String modelName) throws IOException {
        if (H_MODELS.containsKey(modelName)) {
            return H_MODELS.get(modelName);
        }
        
        String modelFile = MODELS_DIR + "/H-" + modelName + ".csv";
        Path path = Paths.get(modelFile);
        
        if (!Files.exists(path)) {
            throw new FileNotFoundException("Model file " + modelFile + " not found");
        }
        
        List<String> lines = Files.readAllLines(path);
        int rows = lines.size();
        int cols = lines.get(0).split(",").length;
        
        INDArray H = Nd4j.zeros(rows, cols);
        
        for (int i = 0; i < rows; i++) {
            String[] values = lines.get(i).split(",");
            for (int j = 0; j < cols; j++) {
                H.putScalar(new int[]{i, j}, Double.parseDouble(values[j].trim()));
            }
        }
        
        H_MODELS.put(modelName, H);
        System.out.println("Loaded model H-" + modelName + " with shape [" + rows + ", " + cols + "]");
        return H;
    }
    
    // Calculate regularization
    private static double calculateRegularization(INDArray H, INDArray gVec) {
        INDArray HTg = H.transpose().mmul(gVec);
        double lamComputed = Transforms.abs(HTg).maxNumber().doubleValue() * 0.01;
        return Math.max(lamComputed, 1e-3);
    }
    
    // CGNE algorithm
    private static AlgorithmResult cgne(INDArray H, INDArray gVec, double lam, double tol, int maxIter) {
        int N = (int) H.size(1);
        
        INDArray f = Nd4j.zeros(N, 1);
        INDArray r = gVec.dup();
        INDArray p = H.transpose().mmul(r);
        
        double lamSq = lam * lam;
        double rNormPrev = r.norm2Number().doubleValue();
        
        for (int i = 0; i < maxIter; i++) {
            double pNorm = p.norm2Number().doubleValue();
            if (pNorm < BREAKDOWN_THRESHOLD) {
                System.out.println("CGNE: Numerical breakdown at iteration " + (i + 1) + " (||p||=" + String.format("%.2e", pNorm) + ")");
                return new AlgorithmResult(f, maxIter);
            }
            
            INDArray Hp = H.mmul(p);
            
            double rDotR = r.transpose().mmul(r).getDouble(0);
            double HpDotHp = Hp.transpose().mmul(Hp).getDouble(0);
            double pDotP = p.transpose().mmul(p).getDouble(0);
            
            double denominator = HpDotHp + lamSq * pDotP;
            
            if (denominator < MIN_THRESHOLD) {
                System.out.println("CGNE: Division by near-zero at iteration " + (i + 1) + " (denom=" + String.format("%.2e", denominator) + ")");
                return new AlgorithmResult(f, maxIter);
            }
            
            double alpha = rDotR / denominator;
            
            f = f.add(p.mul(alpha));
            r = r.sub(Hp.mul(alpha));
            
            double rNorm = r.norm2Number().doubleValue();
            double epsilon = Math.abs(rNorm - rNormPrev);
            
            if (epsilon < tol) {
                System.out.println("CGNE converged at iteration " + (i + 1) + " with error " + String.format("%.2e", epsilon));
                return new AlgorithmResult(f, i + 1);
            }
            
            double rNewDotRNew = r.transpose().mmul(r).getDouble(0);
            
            if (rDotR < MIN_THRESHOLD) {
                System.out.println("CGNE: Division by near-zero in beta calculation at iteration " + (i + 1));
                return new AlgorithmResult(f, maxIter);
            }
            
            double beta = rNewDotRNew / rDotR;
            
            INDArray HTr = H.transpose().mmul(r);
            p = HTr.add(p.mul(beta));
            
            rNormPrev = rNorm;
        }
        
        return new AlgorithmResult(f, maxIter);
    }
    
    // CGNR algorithm
    private static AlgorithmResult cgnr(INDArray H, INDArray gVec, double lam, double tol, int maxIter) {
        int N = (int) H.size(1);
        
        INDArray f = Nd4j.zeros(N, 1);
        INDArray r = gVec.dup();
        INDArray z = H.transpose().mmul(r);
        INDArray p = z.dup();
        
        double lamSq = lam * lam;
        double rNormPrev = r.norm2Number().doubleValue();
        double zNormSq = z.transpose().mmul(z).getDouble(0);
        
        for (int i = 0; i < maxIter; i++) {
            INDArray w = H.mmul(p);
            
            double wNormSq = w.transpose().mmul(w).getDouble(0);
            double pNormSq = p.transpose().mmul(p).getDouble(0);
            
            if (wNormSq < BREAKDOWN_THRESHOLD) {
                System.out.println("CGNR: Numerical breakdown at iteration " + (i + 1) + " (||w||²=" + String.format("%.2e", wNormSq) + ")");
                return new AlgorithmResult(f, maxIter);
            }
            
            double denominator = wNormSq + lamSq * pNormSq;
            
            if (denominator < MIN_THRESHOLD) {
                System.out.println("CGNR: Division by near-zero at iteration " + (i + 1) + " (denom=" + String.format("%.2e", denominator) + ")");
                return new AlgorithmResult(f, maxIter);
            }
            
            double alpha = zNormSq / denominator;
            
            f = f.add(p.mul(alpha));
            r = r.sub(w.mul(alpha));
            
            double rNorm = r.norm2Number().doubleValue();
            double epsilon = Math.abs(rNorm - rNormPrev);
            
            if (epsilon < tol) {
                System.out.println("CGNR converged at iteration " + (i + 1) + " with error " + String.format("%.2e", epsilon));
                return new AlgorithmResult(f, i + 1);
            }
            
            z = H.transpose().mmul(r);
            double zNewNormSq = z.transpose().mmul(z).getDouble(0);
            
            if (zNormSq < MIN_THRESHOLD) {
                System.out.println("CGNR: Division by near-zero in beta calculation at iteration " + (i + 1));
                return new AlgorithmResult(f, maxIter);
            }
            
            double beta = zNewNormSq / zNormSq;
            
            p = z.add(p.mul(beta));
            
            rNormPrev = rNorm;
            zNormSq = zNewNormSq;
        }
        
        return new AlgorithmResult(f, maxIter);
    }
    
    static class AlgorithmResult {
        INDArray result;
        int iterations;
        
        AlgorithmResult(INDArray result, int iterations) {
            this.result = result;
            this.iterations = iterations;
        }
    }
    
    // Execute task
    private static void executeTask(Task task) {
        synchronized (tasksLock) {
            currentRunningTasks++;
        }
        
        task.startTime = System.currentTimeMillis() / 1000.0;
        
        try {
            INDArray H = loadHModel(task.model);
            INDArray gVec = task.signal;
            
            System.out.println("\n============================================================");
            System.out.println("Processing task: " + task.creator + " | Model: " + task.model + " | Algorithm: " + task.algorithm + " | ID: " + task.requestId);
            
            double lam = calculateRegularization(H, gVec);
            System.out.println("Regularization coefficient (λ): " + String.format("%.6e", lam));
            
            AlgorithmResult algorithmResult;
            if (task.algorithm.equals("cgne")) {
                algorithmResult = cgne(H, gVec, lam, TOLERANCE, MAX_ITERATIONS);
            } else if (task.algorithm.equals("cgnr")) {
                algorithmResult = cgnr(H, gVec, lam, TOLERANCE, MAX_ITERATIONS);
            } else {
                throw new IllegalArgumentException("Unknown algorithm: " + task.algorithm);
            }
            
            task.iterations = algorithmResult.iterations;
            task.endTime = System.currentTimeMillis() / 1000.0;
            saveData(algorithmResult.result, task);
            
            System.out.println("Task completed in " + String.format("%.2f", task.endTime - task.startTime) + "s");
            System.out.println("============================================================\n");
            
        } catch (Exception e) {
            System.err.println("Task execution failed: " + e.getMessage());
            e.printStackTrace();
            task.endTime = System.currentTimeMillis() / 1000.0;
        } finally {
            synchronized (tasksLock) {
                currentRunningTasks--;
            }
        }
    }
    
    // Save data
    private static void saveData(INDArray result, Task task) throws IOException {
        String imageId = "java-" + task.creator + "-" + task.requestId;
        String imageFilename = imageId + ".png";
        
        long totalPixels = result.length();
        int pixels = (int) Math.sqrt(totalPixels);
        String pixelSize = pixels + "x" + pixels;
        
        // Clean data - replace NaN and Inf with zeros
        INDArray cleanResult = result.dup();
        for (int i = 0; i < cleanResult.length(); i++) {
            double val = cleanResult.getDouble(i);
            if (Double.isNaN(val) || Double.isInfinite(val)) {
                cleanResult.putScalar(i, 0.0);
            }
        }
        result = cleanResult;
        
        double minVal = result.minNumber().doubleValue();
        double maxVal = result.maxNumber().doubleValue();
        double meanVal = result.meanNumber().doubleValue();
        double stdVal = result.stdNumber().doubleValue();
        
        System.out.println("Result stats - min: " + String.format("%.6e", minVal) + ", max: " + String.format("%.6e", maxVal) + 
                          ", mean: " + String.format("%.6e", meanVal) + ", std: " + String.format("%.6e", stdVal));
        
        // Normalize to 0-255
        INDArray resultNormalized;
        if (maxVal == minVal) {
            System.out.println("Warning: All values are constant (" + minVal + "). Creating blank image.");
            resultNormalized = Nd4j.zeros(result.shape());
        } else {
            resultNormalized = result.sub(minVal).div(maxVal - minVal).mul(255);
        }
        
        // Reshape to 2D if needed
        if (resultNormalized.rank() == 1 || (resultNormalized.rank() == 2 && resultNormalized.size(1) == 1)) {
            resultNormalized = resultNormalized.reshape(pixels, pixels);
        }
        
        // Create BufferedImage
        BufferedImage img = new BufferedImage(pixels, pixels, BufferedImage.TYPE_BYTE_GRAY);
        for (int i = 0; i < pixels; i++) {
            for (int j = 0; j < pixels; j++) {
                int value = (int) resultNormalized.getDouble(i, j);
                value = Math.max(0, Math.min(255, value));
                int rgb = (value << 16) | (value << 8) | value;
                img.setRGB(j, i, rgb);
            }
        }
        
        File outputFile = new File(OUTPUTS_DIR + "/" + imageFilename);
        ImageIO.write(img, "png", outputFile);
        System.out.println("Saved image: " + imageFilename + " (shape: [" + pixels + ", " + pixels + "])");
        
        // Update JSON metadata
        Map<String, Object> data = new HashMap<>();
        File jsonFile = new File(RESULTS_JSON);
        if (jsonFile.exists()) {
            try (FileReader reader = new FileReader(jsonFile)) {
                data = gson.fromJson(reader, Map.class);
                if (data == null) {
                    data = new HashMap<>();
                }
            }
        }
        
        DateTimeFormatter formatter = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss.SSS");
        Map<String, Object> taskData = new HashMap<>();
        taskData.put("algorithm", task.algorithm);
        taskData.put("iterations", task.iterations);
        taskData.put("pixel_size", pixelSize);
        taskData.put("request_time", LocalDateTime.now().minusNanos((long)((System.currentTimeMillis() / 1000.0 - task.requestTime) * 1e9)).format(formatter));
        taskData.put("start_time", LocalDateTime.now().minusNanos((long)((System.currentTimeMillis() / 1000.0 - task.startTime) * 1e9)).format(formatter));
        taskData.put("end_time", LocalDateTime.now().minusNanos((long)((System.currentTimeMillis() / 1000.0 - task.endTime) * 1e9)).format(formatter));
        
        data.put(imageId, taskData);
        
        try (FileWriter writer = new FileWriter(jsonFile)) {
            gson.toJson(data, writer);
        }
        
        System.out.println("Updated metadata: " + RESULTS_JSON);
    }
    
    // Worker thread
    private static void worker() {
        while (running) {
            try {
                Task task = TASK_QUEUE.poll(1, TimeUnit.SECONDS);
                if (task != null) {
                    executeTask(task);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            } catch (Exception e) {
                System.err.println("Worker error: " + e.getMessage());
                e.printStackTrace();
            }
        }
    }
    
    // Start workers
    private static void startWorkers() {
        for (int i = 0; i < MAX_WORKERS; i++) {
            executor.submit(Main::worker);
        }
    }
    
    // API Endpoints
    private static void handleRequest(Context ctx) {
        try {
            UploadedFile signalFile = ctx.uploadedFile("signal");
            String creator = ctx.formParam("creator");
            String model = ctx.formParam("model");
            String algorithm = ctx.formParam("algorithm");
            int requestId = Integer.parseInt(ctx.formParam("request_id"));
            
            if (signalFile == null) {
                ctx.status(400).json(Map.of("error", "Signal file is required"));
                return;
            }
            
            // Read signal data
            BufferedReader reader = new BufferedReader(new InputStreamReader(signalFile.content()));
            List<Double> values = new ArrayList<>();
            String line;
            while ((line = reader.readLine()) != null) {
                String[] parts = line.split(",");
                for (String part : parts) {
                    values.add(Double.parseDouble(part.trim()));
                }
            }
            
            INDArray signalData = Nd4j.create(values.size(), 1);
            for (int i = 0; i < values.size(); i++) {
                signalData.putScalar(i, 0, values.get(i));
            }
            
            Task task = new Task(creator, signalData, model, algorithm, System.currentTimeMillis() / 1000.0, requestId);
            TASK_QUEUE.put(task);
            
            Map<String, Object> response = new HashMap<>();
            response.put("message", "Task scheduled. Model: " + model + ", Algorithm: " + algorithm + ", ID: " + requestId + ".");
            response.put("model", model);
            response.put("algorithm", algorithm);
            response.put("request_id", requestId);
            ctx.json(response);
            
        } catch (Exception e) {
            Map<String, String> errorResponse = new HashMap<>();
            errorResponse.put("error", "Error processing request: " + e.getMessage());
            ctx.status(500).json(errorResponse);
            e.printStackTrace();
        }
    }
    
    private static void handleStatus(Context ctx) {
        Map<String, Object> status = new HashMap<>();
        status.put("queue_size", TASK_QUEUE.size());
        status.put("workers_running", running);
        status.put("models_loaded", new ArrayList<>(H_MODELS.keySet()));
        status.put("current_running_tasks", currentRunningTasks);
        
        ctx.json(status);
    }
}