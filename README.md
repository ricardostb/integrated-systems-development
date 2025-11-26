# Integrated Systems Development

Reconstrução de imagens com CGNR e CGNE, com servidores Python e Java.

## Uso

### Servidor Java

```bash
cd javabackend/

gradle clean run
```

### Servidor Python

```bash
cd pybackend/

fastapi dev main.py
```

### Cliente

```bash
python3 client.py --new "nome" py/java

python3 relatorio.py
```
