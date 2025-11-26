import json
import os
from datetime import datetime
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Configurações
PYTHON_OUTPUTS_DIR = "pybackend/outputs"
JAVA_OUTPUTS_DIR = "javabackend/outputs"
PYTHON_JSON = f"{PYTHON_OUTPUTS_DIR}/PYRESULTS.json"
JAVA_JSON = f"{JAVA_OUTPUTS_DIR}/JAVARESULTS.json"
REPORT_OUTPUT = f"relatorio_comparativo.png"

def load_json_data(filepath):
    """Carrega dados JSON do arquivo."""
    if not os.path.exists(filepath):
        print(f"Arquivo não encontrado: {filepath}")
        return {}
    
    with open(filepath, 'r') as f:
        return json.load(f)

def load_image(image_id):
    """Carrega imagem do diretório de outputs correto."""
    # Determinar o diretório baseado no prefixo do image_id
    if image_id.startswith('py-'):
        image_path = f"{PYTHON_OUTPUTS_DIR}/{image_id}.png"
    elif image_id.startswith('java-'):
        image_path = f"{JAVA_OUTPUTS_DIR}/{image_id}.png"
    else:
        return None
    
    if os.path.exists(image_path):
        return Image.open(image_path)
    return None

def calculate_duration(start_time, end_time):
    """Calcula duração entre dois timestamps."""
    try:
        start = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S.%f')
        end = datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S.%f')
        duration = (end - start).total_seconds()
        return f"{duration:.3f}s"
    except:
        return "N/A"

def calculate_summary_statistics(py_data, java_data, pairs):
    """Calcula estatísticas gerais para o sumário."""
    stats = {
        'py_total': len(py_data),
        'java_total': len(java_data),
        'pairs_total': len(pairs),
        'py_avg_duration': 0,
        'java_avg_duration': 0,
        'py_avg_iterations': 0,
        'java_avg_iterations': 0,
        'algorithms': set()
    }
    
    py_durations = []
    java_durations = []
    py_iterations = []
    java_iterations = []
    
    for pair in pairs:
        # Calcular durações
        py_info = pair['py_info']
        java_info = pair['java_info']
        
        try:
            py_start = datetime.strptime(py_info.get('start_time', ''), '%Y-%m-%d %H:%M:%S.%f')
            py_end = datetime.strptime(py_info.get('end_time', ''), '%Y-%m-%d %H:%M:%S.%f')
            py_durations.append((py_end - py_start).total_seconds())
        except:
            pass
        
        try:
            java_start = datetime.strptime(java_info.get('start_time', ''), '%Y-%m-%d %H:%M:%S.%f')
            java_end = datetime.strptime(java_info.get('end_time', ''), '%Y-%m-%d %H:%M:%S.%f')
            java_durations.append((java_end - java_start).total_seconds())
        except:
            pass
        
        # Coletar iterações
        py_iterations.append(py_info.get('iterations', 0))
        java_iterations.append(java_info.get('iterations', 0))
        
        # Coletar algoritmos
        stats['algorithms'].add(py_info.get('algorithm', 'N/A').upper())
    
    # Calcular médias
    if py_durations:
        stats['py_avg_duration'] = sum(py_durations) / len(py_durations)
    if java_durations:
        stats['java_avg_duration'] = sum(java_durations) / len(java_durations)
    if py_iterations:
        stats['py_avg_iterations'] = sum(py_iterations) / len(py_iterations)
    if java_iterations:
        stats['java_avg_iterations'] = sum(java_iterations) / len(java_iterations)
    
    return stats

def generate_report():
    """Gera relatório comparativo entre Python e Java."""
    
    # Carregar dados
    py_data = load_json_data(PYTHON_JSON)
    java_data = load_json_data(JAVA_JSON)
    
    if not py_data and not java_data:
        print("Nenhum dado encontrado para gerar relatório.")
        return
    
    # Encontrar pares correspondentes (mesmo creator e request_id)
    pairs = []
    
    for py_id, py_info in py_data.items():
        # Extrair creator e request_id do image_id (formato: py-creator-requestid)
        parts = py_id.split('-')
        if len(parts) >= 3:
            creator = '-'.join(parts[1:-1])
            request_id = parts[-1]
            
            # Procurar correspondente em Java
            java_id = f"java-{creator}-{request_id}"
            if java_id in java_data:
                pairs.append({
                    'creator': creator,
                    'request_id': request_id,
                    'py_id': py_id,
                    'java_id': java_id,
                    'py_info': py_info,
                    'java_info': java_data[java_id]
                })
    
    if not pairs:
        print("Nenhum par correspondente encontrado entre Python e Java.")
        return
    
    # Calcular estatísticas gerais
    stats = calculate_summary_statistics(py_data, java_data, pairs)
    
    # Criar figura para o relatório (adicionar espaço para sumário)
    num_pairs = len(pairs)
    fig = plt.figure(figsize=(20, 4 + 6 * num_pairs))
    
    # Adicionar sumário geral no topo
    ax_summary = plt.subplot(num_pairs + 1, 1, 1)
    ax_summary.axis('off')
    
    # Determinar qual implementação foi mais rápida
    faster = "PYTHON" if stats['py_avg_duration'] < stats['java_avg_duration'] else "JAVA"
    time_diff = abs(stats['py_avg_duration'] - stats['java_avg_duration'])
    
    summary_text = f"""
╔═══════════════════════════════════════════════════════════════════════════════════════════╗
║                           SUMÁRIO GERAL - PYTHON vs JAVA                                  ║
╚═══════════════════════════════════════════════════════════════════════════════════════════╝

ESTATÍSTICAS GERAIS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total de imagens Python:        {stats['py_total']}
Total de imagens Java:          {stats['java_total']}
Total de pares comparados:      {stats['pairs_total']}
Algoritmos utilizados:          {', '.join(stats['algorithms'])}

DESEMPENHO MÉDIO:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Python - Duração média:         {stats['py_avg_duration']:.3f}s
Java   - Duração média:         {stats['java_avg_duration']:.3f}s
Diferença:                      {time_diff:.3f}s
Implementação mais rápida:      {faster}

ITERAÇÕES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Python - Média de iterações:    {stats['py_avg_iterations']:.1f}
Java   - Média de iterações:    {stats['java_avg_iterations']:.1f}
Diferença:                      {abs(stats['py_avg_iterations'] - stats['java_avg_iterations']):.1f}
"""
    
    ax_summary.text(0.05, 0.95, summary_text, fontsize=11, verticalalignment='top',
                   fontfamily='monospace', 
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5, edgecolor='darkblue', linewidth=2))
    
    for idx, pair in enumerate(pairs):
        # Carregar imagens
        py_img = load_image(pair['py_id'])
        java_img = load_image(pair['java_id'])
        
        # Criar grade 1x3 para cada par (Python, Java, Informações)
        # Ajustar índice para considerar o sumário
        base_idx = (idx + 1) * 3 + 1
        
        # Imagem Python
        ax1 = plt.subplot(num_pairs + 1, 3, base_idx)
        if py_img:
            ax1.imshow(py_img, cmap='gray')
        else:
            ax1.text(0.5, 0.5, 'Imagem\nnão encontrada', 
                    ha='center', va='center', fontsize=12)
        ax1.set_title(f'Python - {pair["py_id"]}', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Imagem Java
        ax2 = plt.subplot(num_pairs + 1, 3, base_idx + 1)
        if java_img:
            ax2.imshow(java_img, cmap='gray')
        else:
            ax2.text(0.5, 0.5, 'Imagem\nnão encontrada', 
                    ha='center', va='center', fontsize=12)
        ax2.set_title(f'Java - {pair["java_id"]}', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # Informações comparativas
        ax3 = plt.subplot(num_pairs + 1, 3, base_idx + 2)
        ax3.axis('off')
        
        # Preparar texto informativo
        py_info = pair['py_info']
        java_info = pair['java_info']
        
        py_duration = calculate_duration(py_info.get('start_time', 'N/A'), 
                                        py_info.get('end_time', 'N/A'))
        java_duration = calculate_duration(java_info.get('start_time', 'N/A'), 
                                          java_info.get('end_time', 'N/A'))
        
        info_text = f"""
INFORMAÇÕES COMPARATIVAS
{'='*40}

Creator: {pair['creator']}
Request ID: {pair['request_id']}

{'─'*40}
PYTHON:
{'─'*40}
Algoritmo: {py_info.get('algorithm', 'N/A').upper()}
Iterações: {py_info.get('iterations', 'N/A')}
Tamanho: {py_info.get('pixel_size', 'N/A')}
Início: {py_info.get('start_time', 'N/A')}
Término: {py_info.get('end_time', 'N/A')}
Duração: {py_duration}

{'─'*40}
JAVA:
{'─'*40}
Algoritmo: {java_info.get('algorithm', 'N/A').upper()}
Iterações: {java_info.get('iterations', 'N/A')}
Tamanho: {java_info.get('pixel_size', 'N/A')}
Início: {java_info.get('start_time', 'N/A')}
Término: {java_info.get('end_time', 'N/A')}
Duração: {java_duration}

{'─'*40}
DIFERENÇAS:
{'─'*40}
Δ Iterações: {abs(py_info.get('iterations', 0) - java_info.get('iterations', 0))}
"""
        
        ax3.text(0.05, 0.95, info_text, fontsize=10, verticalalignment='top',
                fontfamily='monospace', bbox=dict(boxstyle='round', 
                facecolor='wheat', alpha=0.3))
    
    plt.suptitle('RELATÓRIO COMPARATIVO - PYTHON vs JAVA', 
                fontsize=16, fontweight='bold', y=0.998)
    plt.tight_layout()
    
    # Salvar relatório
    plt.savefig(REPORT_OUTPUT, dpi=150, bbox_inches='tight')
    print(f"\n{'='*60}")
    print(f"Relatório gerado com sucesso!")
    print(f"Arquivo: {REPORT_OUTPUT}")
    print(f"Total de pares comparados: {num_pairs}")
    print(f"Implementação mais rápida: {faster} ({time_diff:.3f}s de diferença)")
    print(f"{'='*60}\n")
    
    # Também mostrar na tela (opcional)
    # plt.show()

if __name__ == "__main__":
    generate_report()