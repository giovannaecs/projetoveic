"""
╔══════════════════════════════════════════════════════════════╗
║               EXTRAÇÃO DE TEXTO (ocr.py)                    ║
╚══════════════════════════════════════════════════════════════╝

Este módulo usa OCR (Optical Character Recognition) para ler
o texto da região da placa detectada.

O que é OCR?
  OCR é a tecnologia de "ler" texto em imagens. O sistema analisa
  os padrões visuais dos caracteres e os converte em texto digital.

Opções de OCR suportadas neste projeto:
  1. EasyOCR  → Mais fácil de instalar, baseado em deep learning
  2. Tesseract → Mais preciso para placas, requer instalação extra

Por padrão, tentamos EasyOCR. Se não estiver instalado,
orientamos sobre como instalar.

Pós-processamento do texto:
  Após o OCR, limpamos o texto para ficar no formato de placa:
  - Remove espaços e caracteres especiais
  - Mantém apenas letras e números
  - Converte para maiúsculas
  - Verifica se tem tamanho plausível (mínimo 4 caracteres)
"""

import re           # Expressões regulares (para limpar o texto)
import cv2          # OpenCV (para pré-processar a imagem)
from detector import preprocessar_placa  # Nossa função de pré-processamento

# ──────────────────────────────────────────────────────────────
# INICIALIZAÇÃO DO OCR
# Tentamos carregar o EasyOCR. Se não estiver disponível,
# tentamos o Tesseract. Se nenhum estiver disponível, usamos
# um stub que orienta o usuário.
# ──────────────────────────────────────────────────────────────

MOTOR_OCR = None  # Qual motor OCR está disponível
reader_easyocr = None  # Instância do EasyOCR

# ── Tentativa 1: EasyOCR ───────────────────────────────────
try:
    import easyocr
    
    print("⏳ Inicializando EasyOCR (pode demorar na primeira vez)...")
    # Carregamos os modelos para português e inglês
    # gpu=False → usa CPU (mais compatível, porém mais lento)
    reader_easyocr = easyocr.Reader(["pt", "en"], gpu=False)
    MOTOR_OCR = "easyocr"
    print("✔ EasyOCR carregado com sucesso!")

except ImportError:
    print("⚠ EasyOCR não instalado. Tentando Tesseract...")

# ── Tentativa 2: Tesseract (via pytesseract) ───────────────
if MOTOR_OCR is None:
    try:
        import pytesseract
        # Testa se o Tesseract está instalado no sistema
        pytesseract.get_tesseract_version()
        MOTOR_OCR = "tesseract"
        print("✔ Tesseract carregado com sucesso!")
    except Exception:
        print("⚠ Tesseract também não encontrado.")

# ── Nenhum OCR disponível ──────────────────────────────────
if MOTOR_OCR is None:
    print("\n" + "="*55)
    print("❌ NENHUM MOTOR OCR ENCONTRADO!")
    print("="*55)
    print("Por favor, instale um dos seguintes:")
    print()
    print("  Opção 1 - EasyOCR (recomendado):")
    print("    pip install easyocr")
    print()
    print("  Opção 2 - Tesseract:")
    print("    pip install pytesseract")
    print("    # Também instale o Tesseract no sistema:")
    print("    # Windows: https://github.com/UB-Mannheim/tesseract/wiki")
    print("    # Linux:   sudo apt install tesseract-ocr")
    print("    # macOS:   brew install tesseract")
    print("="*55)


# ──────────────────────────────────────────────────────────────
# FUNÇÃO PRINCIPAL: extrair_texto
# ──────────────────────────────────────────────────────────────
def extrair_texto(imagem_placa):
    """
    Extrai o texto de uma imagem de placa usando OCR.
    
    Parâmetros:
      imagem_placa : imagem (recorte) da região da placa
    
    Retorna:
      string com o texto da placa (ex: "ABC1234")
      None se não conseguiu extrair texto válido
    """
    
    if MOTOR_OCR is None:
        return None
    
    # ── Pré-processamento: melhora a imagem antes do OCR ──────
    # Convertemos para escala de cinza e binarizamos
    imagem_processada = preprocessar_placa(imagem_placa)
    
    # ── OCR: extrai o texto da imagem ─────────────────────────
    if MOTOR_OCR == "easyocr":
        texto_bruto = _ocr_com_easyocr(imagem_processada)
    elif MOTOR_OCR == "tesseract":
        texto_bruto = _ocr_com_tesseract(imagem_processada)
    else:
        return None
    
    # ── Pós-processamento: limpa e valida o texto ─────────────
    texto_limpo = _limpar_texto(texto_bruto)
    
    return texto_limpo if texto_limpo else None


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: _ocr_com_easyocr
# ──────────────────────────────────────────────────────────────
def _ocr_com_easyocr(imagem):
    """
    Usa EasyOCR para ler o texto da imagem.
    
    EasyOCR retorna uma lista de tuplas:
      [(bbox, texto, confiança), ...]
    
    bbox      → coordenadas do texto na imagem
    texto     → o texto encontrado
    confiança → número entre 0 e 1 (1 = máxima confiança)
    """
    
    try:
        # allowlist → limita os caracteres reconhecidos a letras e números
        # Isso reduz erros de OCR para placas (evita !, @, #, etc.)
        resultados = reader_easyocr.readtext(
            imagem,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz",
            detail=1  # Retorna detalhes (bbox + confiança)
        )
        
        if not resultados:
            return ""
        
        # Filtra resultados com confiança mínima de 40%
        # (placas parcialmente legíveis ainda podem ser úteis)
        textos_confiaveis = [
            texto for (bbox, texto, confianca) in resultados
            if confianca >= 0.4
        ]
        
        # Junta todos os textos detectados
        texto_completo = " ".join(textos_confiaveis)
        return texto_completo
    
    except Exception as e:
        print(f"  ⚠ Erro no EasyOCR: {e}")
        return ""


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: _ocr_com_tesseract
# ──────────────────────────────────────────────────────────────
def _ocr_com_tesseract(imagem):
    """
    Usa Tesseract para ler o texto da imagem.
    
    Configurações do Tesseract:
      --psm 7  → trata a imagem como uma única linha de texto
                 Ideal para placas que têm apenas uma linha
      --oem 3  → usa LSTM (rede neural) + método clássico
    """
    
    try:
        import pytesseract
        
        # Configuração otimizada para leitura de placas
        config_tesseract = (
            "--psm 7 "           # Uma única linha de texto
            "--oem 3 "           # LSTM + Clássico
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        
        texto = pytesseract.image_to_string(imagem, config=config_tesseract)
        return texto
    
    except Exception as e:
        print(f"  ⚠ Erro no Tesseract: {e}")
        return ""


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: _limpar_texto
# ──────────────────────────────────────────────────────────────
def _limpar_texto(texto_bruto):
    """
    Limpa e valida o texto extraído pelo OCR.
    
    O OCR frequentemente retorna caracteres extras, espaços,
    e ruídos. Esta função filtra para obter apenas o texto
    relevante da placa.
    
    Parâmetros:
      texto_bruto : string retornada pelo OCR
    
    Retorna:
      texto limpo (apenas letras e números) ou None
    """
    
    if not texto_bruto:
        return None
    
    # ── Passo 1: Maiúsculas ────────────────────────────────
    texto = texto_bruto.upper()
    
    # ── Passo 2: Remove tudo que não é letra ou número ─────
    # \W = qualquer caractere que não seja letra, número ou _
    # Estamos mantendo apenas [A-Z0-9]
    texto = re.sub(r'[^A-Z0-9]', '', texto)
    
    # ── Passo 3: Correções comuns de OCR ───────────────────
    # O OCR frequentemente confunde caracteres similares em placas:
    texto = _corrigir_confusoes_ocr(texto)
    
    # ── Passo 4: Validação mínima ──────────────────────────
    # Uma placa precisa ter pelo menos 4 caracteres para ser válida
    # (ex: "AB12" seria um mínimo absoluto)
    if len(texto) < 4:
        return None
    
    # Limita a 8 caracteres (placas brasileiras têm 7)
    # O +1 dá margem para pequenos erros de segmentação
    texto = texto[:8]
    
    return texto


# ──────────────────────────────────────────────────────────────
# FUNÇÃO: _corrigir_confusoes_ocr
# ──────────────────────────────────────────────────────────────
def _corrigir_confusoes_ocr(texto):
    """
    Corrige confusões comuns que o OCR faz em placas.
    
    Em placas, sabemos que certas posições são letras e outras
    são números. Por exemplo, nas placas brasileiras antigas
    (ABC-1234), as 3 primeiras são letras e as 4 últimas são números.
    
    Confusões frequentes:
      O (letra) ↔ 0 (zero)
      I (letra) ↔ 1 (número)
      S (letra) ↔ 5 (número)
      B (letra) ↔ 8 (número)
    
    NOTA: Esta função é simplificada. Em produção, você usaria
    o padrão específico da placa (ex: Mercosul: LLLNLNN)
    """
    
    # Mapeamento de confusões comuns
    # Chave = o que o OCR frequentemente retorna
    # Valor = o que provavelmente deveria ser (baseado no contexto)
    
    # Por simplicidade, tentamos detectar o padrão da placa
    # e aplicar as correções apropriadas por posição
    
    if len(texto) >= 7:
        # Placa brasileira antiga: AAA9999
        if _parece_padrao_antigo(texto[:7]):
            return _corrigir_padrao_antigo(texto[:7])
        
        # Placa Mercosul: AAA9A99
        if _parece_padrao_mercosul(texto[:7]):
            return _corrigir_padrao_mercosul(texto[:7])
    
    return texto  # Sem correção específica


def _parece_padrao_antigo(texto):
    """Verifica se o texto parece com padrão antigo: 3 letras + 4 números."""
    if len(texto) < 7:
        return False
    # As 3 primeiras devem ser letras/similares, as 4 últimas números/similares
    return True  # Simplificado: deixamos a correção tentar


def _parece_padrao_mercosul(texto):
    """Verifica se o texto parece com padrão Mercosul: LLL9L99."""
    return len(texto) >= 7


def _corrigir_padrao_antigo(texto):
    """
    Corrige o texto assumindo padrão antigo: AAA9999.
    Posições 0-2: devem ser LETRAS
    Posições 3-6: devem ser NÚMEROS
    """
    confusao_letra = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}
    confusao_numero = {'O': '0', 'I': '1', 'S': '5', 'B': '8'}
    
    resultado = list(texto)
    
    # Primeiros 3: forçar letras
    for i in range(min(3, len(resultado))):
        if resultado[i] in confusao_letra:
            resultado[i] = confusao_letra[resultado[i]]
    
    # Últimos 4: forçar números
    for i in range(3, min(7, len(resultado))):
        if resultado[i] in confusao_numero:
            resultado[i] = confusao_numero[resultado[i]]
    
    return ''.join(resultado)


def _corrigir_padrao_mercosul(texto):
    """
    Corrige o texto assumindo padrão Mercosul: AAA9A99.
    Posições 0-2: letras
    Posição  3:   número
    Posição  4:   letra
    Posições 5-6: números
    """
    confusao_letra = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}
    confusao_numero = {'O': '0', 'I': '1', 'S': '5', 'B': '8'}
    
    resultado = list(texto)
    posicoes_letra = [0, 1, 2, 4]
    posicoes_numero = [3, 5, 6]
    
    for i in posicoes_letra:
        if i < len(resultado) and resultado[i] in confusao_letra:
            resultado[i] = confusao_letra[resultado[i]]
    
    for i in posicoes_numero:
        if i < len(resultado) and resultado[i] in confusao_numero:
            resultado[i] = confusao_numero[resultado[i]]
    
    return ''.join(resultado)
