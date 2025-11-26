import io
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image

# =====================================================================
# CONFIGURATION
# =====================================================================

MAX_WORKERS = 4
OUTPUTS_DIR = "outputs"
MODELS_DIR = "../models"
RESULTS_JSON = f"{OUTPUTS_DIR}/PYRESULTS.json"

# Algorithm parameters
TOLERANCE = 1e-4
MAX_ITERATIONS = 10
MIN_THRESHOLD = 1e-12
BREAKDOWN_THRESHOLD = 1e-16

# =====================================================================
# DATA STRUCTURES
# =====================================================================

class Task:
    def __init__(self, creator: str, signal: np.ndarray, model: str, algorithm: str, request_time: float, request_id: int):
        self.creator = creator
        self.signal = signal
        self.model = model
        self.algorithm = algorithm
        self.request_time = request_time
        self.request_id = request_id
        self.start_time = 0.0
        self.end_time = 0.0
        self.iterations = 0

# =====================================================================
# GLOBAL STATE
# =====================================================================

H_MODELS = {}
TASK_QUEUE = queue.Queue()
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
running = threading.Event()
running.set()

# Global counter of tasks being executed
CURRENT_RUNNING_TASKS = 0
CURRENT_RUNNING_TASKS_LOCK = threading.Lock()

app = FastAPI()

# =====================================================================
# MODEL LOADING
# =====================================================================

def load_h_model(model_name: str) -> np.ndarray:
    """Load H model from CSV file on demand with caching."""
    if model_name in H_MODELS:
        return H_MODELS[model_name]
    
    model_file = f"{MODELS_DIR}/H-{model_name}.csv"
    
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file {model_file} not found")
    
    try:
        H = np.loadtxt(model_file, delimiter=',')
        H_MODELS[model_name] = H
        print(f"Loaded model H-{model_name} with shape {H.shape}")
        return H
    except Exception as e:
        raise ValueError(f"Error loading model {model_name}: {e}")

# =====================================================================
# SIGNAL PROCESSING
# =====================================================================

def calculate_regularization(H: np.ndarray, g_vec: np.ndarray) -> float:
    """
    Calculate regularization coefficient (λ).
    λ = max(max(abs(H^T * g)) * 0.01, 1e-3)
    
    Ensures λ has a minimum value to avoid numerical breakdown.
    """
    HT_g = H.T @ g_vec
    lam_computed = np.max(np.abs(HT_g)) * 0.01
    
    # Ensure minimum regularization
    lam = max(lam_computed, 1e-3)
    
    return lam

# =====================================================================
# RECONSTRUCTION ALGORITHMS
# =====================================================================

def cgne(H: np.ndarray, g_vec: np.ndarray, lam: float, tol: float, max_iter: int):
    N = H.shape[1]
    
    f = np.zeros(N)
    r = g_vec.copy()
    p = H.T @ r
    
    lam_sq = lam * lam
    
    r_norm_prev = np.linalg.norm(r)
    
    for i in range(max_iter):
        p_norm = np.linalg.norm(p)
        if p_norm < BREAKDOWN_THRESHOLD:
            print(f"CGNE: Numerical breakdown at iteration {i+1} (||p||={p_norm:.2e})")
            break
        
        Hp = H @ p
        
        r_dot_r = np.dot(r, r)
        Hp_dot_Hp = np.dot(Hp, Hp)
        p_dot_p = np.dot(p, p)
        
        denominator = Hp_dot_Hp + lam_sq * p_dot_p
        
        if denominator < MIN_THRESHOLD:
            print(f"CGNE: Division by near-zero at iteration {i+1} (denom={denominator:.2e})")
            break
        
        alpha = r_dot_r / denominator
        
        f = f + alpha * p
        r = r - alpha * Hp
        
        r_norm = np.linalg.norm(r)
        epsilon = abs(r_norm - r_norm_prev)
        
        if epsilon < tol:
            print(f"CGNE converged at iteration {i+1} with error {epsilon:.2e}")
            return f, i + 1
        
        r_new_dot_r_new = np.dot(r, r)
        
        if r_dot_r < MIN_THRESHOLD:
            print(f"CGNE: Division by near-zero in beta calculation at iteration {i+1}")
            break
        
        beta = r_new_dot_r_new / r_dot_r
        
        HT_r = H.T @ r
        p = HT_r + beta * p
        
        r_norm_prev = r_norm
    
    return f, max_iter

def cgnr(H: np.ndarray, g_vec: np.ndarray, lam: float, tol: float, max_iter: int):
    N = H.shape[1]
    
    f = np.zeros(N)
    r = g_vec.copy()
    z = H.T @ r
    p = z.copy()

    lam_sq = lam * lam
    
    r_norm_prev = np.linalg.norm(r)
    
    for i in range(max_iter):
        w = H @ p
        
        w_norm_sq = np.dot(w, w)
        p_norm_sq = np.dot(p, p)
        
        if w_norm_sq < BREAKDOWN_THRESHOLD:
            print(f"CGNR: Numerical breakdown at iteration {i+1} (||w||²={w_norm_sq:.2e})")
            break
        
        z_norm_sq = np.dot(z, z)
        
        denominator = w_norm_sq + lam_sq * p_norm_sq
        
        if denominator < MIN_THRESHOLD:
            print(f"CGNR: Division by near-zero at iteration {i+1} (denom={denominator:.2e})")
            break
        
        alpha = z_norm_sq / denominator
        
        f = f + alpha * p
        r = r - alpha * w
        
        r_norm = np.linalg.norm(r)
        epsilon = abs(r_norm - r_norm_prev)
        
        if epsilon < tol:
            print(f"CGNR converged at iteration {i+1} with error {epsilon:.2e}")
            return f, i + 1
        
        z = H.T @ r
        
        z_new_norm_sq = np.dot(z, z)
        
        if z_norm_sq < MIN_THRESHOLD:
            print(f"CGNR: Division by near-zero in beta calculation at iteration {i+1}")
            break
        
        beta = z_new_norm_sq / z_norm_sq
        
        p = z + beta * p
        
        r_norm_prev = r_norm
        z_norm_sq = z_new_norm_sq
    
    return f, max_iter

# =====================================================================
# TASK EXECUTION
# =====================================================================

def execute_task(task: Task):
    """Execute a reconstruction task."""
    global CURRENT_RUNNING_TASKS

    # Increase counter when task starts processing
    with CURRENT_RUNNING_TASKS_LOCK:
        CURRENT_RUNNING_TASKS += 1

    task.start_time = time.time()
    
    try:
        # Load model
        H = load_h_model(task.model)
        g_vec = task.signal
        
        print(f"\n{'='*60}")
        print(f"Processing task: {task.creator} | Model: {task.model} | Algorithm: {task.algorithm} | ID: {task.request_id}")
        
        # Calculate regularization coefficient
        lam = calculate_regularization(H, g_vec)
        print(f"Regularization coefficient (λ): {lam:.6e}")
        
        # Run algorithm
        if task.algorithm == "cgne":
            result, iterations = cgne(H, g_vec, lam, TOLERANCE, MAX_ITERATIONS)
        elif task.algorithm == "cgnr":
            result, iterations = cgnr(H, g_vec, lam, TOLERANCE, MAX_ITERATIONS)
        else:
            raise ValueError(f"Unknown algorithm: {task.algorithm}")
        
        task.iterations = iterations
        task.end_time = time.time()
        save_data(result, task)
        
        print(f"Task completed in {task.end_time - task.start_time:.2f}s")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"Task execution failed: {e}")
        task.end_time = time.time()

    finally:
        # Decrease counter when task finishes (success or error)
        with CURRENT_RUNNING_TASKS_LOCK:
            CURRENT_RUNNING_TASKS -= 1

# =====================================================================
# DATA SAVING
# =====================================================================

def save_data(result: np.ndarray, task: Task):
    """Save reconstruction result as image and update metadata."""
    # Generate filename
    image_id = f"py-{task.creator}-{task.request_id}"
    image_filename = f"{image_id}.png"
    
    # Determine pixel dimensions
    if len(result.shape) == 1:
        total_pixels = result.shape[0]
        pixels = int(np.sqrt(total_pixels))
        pixel_size = f"{pixels}x{pixels}"
    elif len(result.shape) == 2:
        height, width = result.shape
        pixel_size = f"{width}x{height}"
    else:
        pixel_size = "unknown"
    
    # Clean data
    if np.any(np.isnan(result)) or np.any(np.isinf(result)):
        print("Warning: Result contains NaN or infinite values. Cleaning...")
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Get statistics
    min_val = result.min()
    max_val = result.max()
    mean_val = result.mean()
    std_val = result.std()
    
    print(f"Result stats - min: {min_val:.6e}, max: {max_val:.6e}, mean: {mean_val:.6e}, std: {std_val:.6e}")
    
    # Simple normalization to 0-255
    if max_val == min_val:
        print(f"Warning: All values are constant ({min_val}). Creating blank image.")
        result_normalized = np.zeros_like(result, dtype=np.uint8)
    else:
        # Direct linear scaling
        result_normalized = ((result - min_val) / (max_val - min_val) * 255).astype(np.uint8)
    
    # Reshape to 2D if needed
    if len(result_normalized.shape) == 1:
        pixels = int(np.sqrt(len(result_normalized)))
        if pixels * pixels == len(result_normalized):
            result_normalized = result_normalized.reshape(pixels, pixels)
        else:
            print(f"Warning: Cannot reshape array of length {len(result_normalized)} to square")
    
    # Save image
    img = Image.fromarray(result_normalized, mode='L')
    img.save(f"{OUTPUTS_DIR}/{image_filename}")
    print(f"Saved image: {image_filename} (shape: {result_normalized.shape})")
    
    # Update JSON metadata
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON, 'r') as f:
            data = json.load(f)
    else:
        data = {}
    
    data[image_id] = {
        "algorithm": task.algorithm,
        "iterations": task.iterations,
        "pixel_size": pixel_size,
        "request_time": datetime.fromtimestamp(task.request_time).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
        "start_time": datetime.fromtimestamp(task.start_time).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
        "end_time": datetime.fromtimestamp(task.end_time).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    }
    
    with open(RESULTS_JSON, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Updated metadata: {RESULTS_JSON}")

# =====================================================================
# WORKER THREAD
# =====================================================================

def worker():
    """Background worker that continuously processes tasks."""
    while running.is_set():
        try:
            task = TASK_QUEUE.get(timeout=1.0)
            execute_task(task)
            TASK_QUEUE.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Worker error: {e}")

def start_workers():
    """Start background worker threads."""
    for _ in range(executor._max_workers):
        executor.submit(worker)

# =====================================================================
# API ENDPOINTS
# =====================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize workers on startup."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    start_workers()
    print(f"Started {MAX_WORKERS} worker threads")

@app.on_event("shutdown")
async def shutdown_event():
    """Gracefully shutdown workers."""
    running.clear()
    executor.shutdown(wait=True)
    print("Workers shut down")

@app.post("/request")
async def send_request(
    signal: UploadFile = File(...),
    creator: str = Form(...),
    model: str = Form(...),
    algorithm: str = Form(...),
    request_id: int = Form(...)
):
    """Submit a reconstruction request."""
    contents = await signal.read()
    signal_data = np.loadtxt(io.StringIO(contents.decode('utf-8')), delimiter=',')
    
    task = Task(
        signal=signal_data,
        creator=creator,
        model=model,
        algorithm=algorithm,
        request_time=time.time(),
        request_id=request_id
    )
    TASK_QUEUE.put(task)
    
    return f"Task scheduled. Model: {model}, Algorithm: {algorithm}, ID: {request_id}."

@app.get("/status")
def get_status():
    """Get current system status."""
    return {
        "queue_size": TASK_QUEUE.qsize(),
        "workers_running": running.is_set(),
        "models_loaded": list(H_MODELS.keys()),
        "current_running_tasks": CURRENT_RUNNING_TASKS,
    }
