"""
╔══════════════════════════════════════════════════════════════╗
║               FUNÇÕES AUXILIARES (utils.py)                 ║
╚══════════════════════════════════════════════════════════════╝

Este módulo contém funções de suporte que não fazem parte da
lógica principal de detecção ou OCR, mas são necessárias para:

  - Criar a estrutura de pastas do projeto
  - Salvar os resultados em CSV e/ou JSON
  - Formatar a saída para exibição no terminal
  - Ler registros anteriores (histórico)

Formato dos logs:
  CSV  → placa,data_hora
         ABC1234,2026-05-27 14:33:22
  
  JSON → [
           {"placa": "ABC1234", "data_hora": "2026-05-27 14:33:22"},
           ...
         ]
"""

import os           # Para criar pastas e verificar arquivos
import csv          # Para escrever arquivos CSV
import json         # Para escrever arquivos JSON
from datetime import datetime  # Para obter data e hora atual


# ──────────────────────────────────────────────────────────────
# CONSTANTES
# ──────────────────────────────────────────────────────────────

# Nomes dos arquivos de log (dentro da pasta de saída)
NOME_ARQUIVO_CSV = "leituras.csv"
NOME_ARQUIVO_JSON = "leituras.json"


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: criar_pastas
# ──────────────────────────────────────────────────────────────
def criar_pastas(pasta_saida):
    """
    Cria a estrutura de pastas necessária para o projeto.
    
    Se as pastas já existirem, não faz nada (exist_ok=True).
    
    Parâmetros:
      pasta_saida : caminho da pasta para salvar os logs
    """
    
    # Cria a pasta principal de saída
    os.makedirs(pasta_saida, exist_ok=True)
    
    print(f"📁 Pasta de saída: {os.path.abspath(pasta_saida)}")


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: salvar_resultado
# ──────────────────────────────────────────────────────────────
def salvar_resultado(placa, config):
    """
    Salva uma leitura de placa com timestamp no formato configurado.
    
    Parâmetros:
      placa  : texto da placa detectada (ex: "ABC1234")
      config : dicionário com configurações:
               - formato_saida : "csv", "json" ou "ambos"
               - pasta_saida   : pasta onde salvar
    """
    
    # ── Gera o timestamp atual ─────────────────────────────
    # datetime.now() retorna data e hora do sistema
    # strftime() formata no padrão legível: "2026-05-27 14:33:22"
    agora = datetime.now()
    data_hora = agora.strftime("%Y-%m-%d %H:%M:%S")
    
    formato = config.get("formato_saida", "csv")
    pasta = config.get("pasta_saida", "output")
    
    # ── Salva no formato escolhido ─────────────────────────
    if formato in ("csv", "ambos"):
        _salvar_csv(placa, data_hora, pasta)
    
    if formato in ("json", "ambos"):
        _salvar_json(placa, data_hora, pasta)


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: _salvar_csv
# ──────────────────────────────────────────────────────────────
def _salvar_csv(placa, data_hora, pasta):
    """
    Salva a leitura em um arquivo CSV (planilha simples).
    
    O arquivo CSV tem o seguinte formato:
      placa,data_hora
      ABC1234,2026-05-27 14:33:22
      XYZ9876,2026-05-27 14:35:10
    
    Usamos mode='a' (append) para adicionar ao final do arquivo,
    sem apagar as leituras anteriores.
    """
    
    caminho = os.path.join(pasta, NOME_ARQUIVO_CSV)
    
    # Verifica se o arquivo já existe (para escrever o cabeçalho)
    arquivo_existe = os.path.isfile(caminho)
    
    # Abre o arquivo em modo append (adiciona ao final)
    # newline='' → necessário para CSV no Windows
    # encoding='utf-8' → suporte a caracteres especiais
    with open(caminho, mode='a', newline='', encoding='utf-8') as arquivo:
        writer = csv.writer(arquivo)
        
        # Escreve o cabeçalho apenas se o arquivo é novo
        if not arquivo_existe:
            writer.writerow(["placa", "data_hora"])
        
        # Escreve a linha com os dados
        writer.writerow([placa, data_hora])
    
    print(f"  💾 CSV: {caminho}")


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: _salvar_json
# ──────────────────────────────────────────────────────────────
def _salvar_json(placa, data_hora, pasta):
    """
    Salva a leitura em um arquivo JSON (formato estruturado).
    
    O arquivo JSON tem o seguinte formato:
    [
      {
        "placa": "ABC1234",
        "data_hora": "2026-05-27 14:33:22"
      },
      ...
    ]
    
    JSON é mais fácil de processar por outros programas e
    é um formato amplamente usado em APIs e web.
    """
    
    caminho = os.path.join(pasta, NOME_ARQUIVO_JSON)
    
    # Nova entrada a ser adicionada
    nova_entrada = {
        "placa": placa,
        "data_hora": data_hora
    }
    
    # ── Lê o arquivo existente (se houver) ────────────────
    leituras_existentes = []
    
    if os.path.isfile(caminho):
        try:
            with open(caminho, 'r', encoding='utf-8') as arquivo:
                conteudo = arquivo.read().strip()
                if conteudo:  # Arquivo não está vazio
                    leituras_existentes = json.loads(conteudo)
        except (json.JSONDecodeError, IOError):
            # Se o arquivo estiver corrompido, começa do zero
            print("  ⚠ Arquivo JSON corrompido, criando novo...")
            leituras_existentes = []
    
    # ── Adiciona a nova entrada ────────────────────────────
    leituras_existentes.append(nova_entrada)
    
    # ── Salva o arquivo atualizado ─────────────────────────
    # indent=2 → formata o JSON com indentação (mais legível)
    # ensure_ascii=False → permite caracteres acentuados
    with open(caminho, 'w', encoding='utf-8') as arquivo:
        json.dump(leituras_existentes, arquivo, indent=2, ensure_ascii=False)
    
    print(f"  💾 JSON: {caminho}")


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: formatar_saida
# ──────────────────────────────────────────────────────────────
def formatar_saida(placa):
    """
    Formata uma mensagem bonita para exibir no terminal quando
    uma placa é detectada.
    
    Parâmetros:
      placa : texto da placa detectada
    
    Retorna:
      string formatada para impressão
    """
    
    agora = datetime.now()
    data_hora = agora.strftime("%Y-%m-%d %H:%M:%S")
    
    linha = "─" * 40
    mensagem = (
        f"\n{linha}\n"
        f"  🚗 PLACA DETECTADA!\n"
        f"  📋 Placa    : {placa}\n"
        f"  🕐 Data/Hora: {data_hora}\n"
        f"{linha}"
    )
    
    return mensagem


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: ler_historico
# ──────────────────────────────────────────────────────────────
def ler_historico(pasta, formato="csv"):
    """
    Lê e exibe o histórico de placas detectadas.
    
    Útil para verificar os registros salvos anteriormente.
    
    Parâmetros:
      pasta   : pasta onde estão os arquivos de log
      formato : "csv" ou "json"
    
    Retorna:
      lista de dicionários com as leituras
    """
    
    leituras = []
    
    if formato == "csv":
        caminho = os.path.join(pasta, NOME_ARQUIVO_CSV)
        
        if not os.path.isfile(caminho):
            print("Nenhum registro CSV encontrado.")
            return []
        
        with open(caminho, 'r', encoding='utf-8') as arquivo:
            reader = csv.DictReader(arquivo)
            leituras = list(reader)
    
    elif formato == "json":
        caminho = os.path.join(pasta, NOME_ARQUIVO_JSON)
        
        if not os.path.isfile(caminho):
            print("Nenhum registro JSON encontrado.")
            return []
        
        with open(caminho, 'r', encoding='utf-8') as arquivo:
            leituras = json.load(arquivo)
    
    return leituras


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: exibir_historico
# ──────────────────────────────────────────────────────────────
def exibir_historico(pasta, formato="csv"):
    """
    Exibe o histórico de leituras no terminal de forma formatada.
    """
    
    leituras = ler_historico(pasta, formato)
    
    if not leituras:
        return
    
    print(f"\n{'═' * 45}")
    print(f"  📋 HISTÓRICO DE LEITURAS ({len(leituras)} registros)")
    print(f"{'═' * 45}")
    print(f"  {'PLACA':<12} │ {'DATA/HORA':<20}")
    print(f"  {'─'*12}─┼─{'─'*20}")
    
    for leitura in leituras[-10:]:  # Exibe os últimos 10
        placa = leitura.get("placa", "???")
        data_hora = leitura.get("data_hora", "???")
        print(f"  {placa:<12} │ {data_hora:<20}")
    
    if len(leituras) > 10:
        print(f"  ... e mais {len(leituras) - 10} registros anteriores")
    
    print(f"{'═' * 45}\n")
