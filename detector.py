"""
╔══════════════════════════════════════════════════════════════╗
║               DETECTOR DE PLACAS (detector.py)              ║
╚══════════════════════════════════════════════════════════════╝

Este módulo é responsável por encontrar a REGIÃO da placa na imagem.

Como funciona a detecção (passo a passo):
  1. Converter a imagem para escala de cinza
  2. Aplicar filtro para suavizar ruídos (Gaussian Blur)
  3. Detectar bordas na imagem (Canny Edge Detection)
  4. Encontrar contornos (formas fechadas nas bordas)
  5. Filtrar contornos com proporção de placa (retangulares)
  6. Retornar a região mais provável de ser uma placa

NOTA EDUCACIONAL:
  Esta abordagem usa processamento de imagem clássico (sem IA/ML).
  É simples de entender, mas funciona melhor com:
  - Imagens bem iluminadas
  - Placa visível e sem muito ângulo
  - Contraste entre placa e fundo

  Para produção, use modelos como YOLO ou Haar Cascades treinados
  especificamente para placas. Aqui usamos Haar Cascade do OpenCV.
"""

import cv2      # OpenCV para processamento de imagem
import numpy as np  # NumPy para operações matemáticas em arrays

# ──────────────────────────────────────────────────────────────
# Tentamos carregar o classificador Haar Cascade para placas.
# Este arquivo XML contém um modelo pré-treinado para detectar
# objetos com características de placa de veículo.
#
# OpenCV vem com vários classificadores prontos. Se o de placas
# não estiver disponível, usamos nossa detecção por contornos.
# ──────────────────────────────────────────────────────────────
import os

# Caminho do classificador Haar para placas russas/genéricas
# (é o mais comum disponível no OpenCV)
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

# Carrega o classificador se o arquivo existir
if os.path.exists(HAAR_CASCADE_PATH):
    classificador_placa = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    USAR_HAAR = True
    print("✔ Classificador Haar Cascade carregado com sucesso.")
else:
    classificador_placa = None
    USAR_HAAR = False
    print("⚠ Haar Cascade não encontrado. Usando detecção por contornos.")


# ──────────────────────────────────────────────────────────────
# FUNÇÃO PRINCIPAL: detectar_placa
# ──────────────────────────────────────────────────────────────
def detectar_placa(imagem):
    """
    Detecta a região da placa em uma imagem.
    
    Parâmetros:
      imagem : imagem BGR (formato padrão do OpenCV)
    
    Retorna:
      (x, y, w, h) : coordenadas da placa detectada
      None         : se nenhuma placa for encontrada
    """
    
    if USAR_HAAR:
        return _detectar_com_haar(imagem)
    else:
        return _detectar_com_contornos(imagem)


# ──────────────────────────────────────────────────────────────
# MÉTODO 1: Detecção com Haar Cascade
# Usa modelo pré-treinado — mais confiável
# ──────────────────────────────────────────────────────────────
def _detectar_com_haar(imagem):
    """
    Usa o classificador Haar Cascade para detectar placas.
    
    O Haar Cascade funciona analisando padrões de luz e sombra
    em diferentes escalas da imagem. Foi treinado com milhares
    de imagens de placas para aprender a reconhecê-las.
    """
    
    # Converte para escala de cinza (Haar Cascade exige isso)
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    
    # Detecta as placas na imagem
    # scaleFactor=1.1 → reduz a imagem em 10% a cada escala
    # minNeighbors=4  → quantas detecções vizinhas confirmam a placa
    # minSize         → tamanho mínimo da placa em pixels
    placas_detectadas = classificador_placa.detectMultiScale(
        cinza,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(60, 20)
    )
    
    if len(placas_detectadas) == 0:
        return None  # Nenhuma placa encontrada
    
    # Se encontrou várias, pega a maior (mais provável de ser a placa principal)
    if len(placas_detectadas) > 1:
        # Ordena por área (w * h) em ordem decrescente e pega a primeira
        placas_detectadas = sorted(
            placas_detectadas,
            key=lambda p: p[2] * p[3],  # w * h = área
            reverse=True
        )
    
    x, y, w, h = placas_detectadas[0]
    return (x, y, w, h)


# ──────────────────────────────────────────────────────────────
# MÉTODO 2: Detecção por análise de contornos
# Abordagem clássica sem modelo treinado — mais didática!
# ──────────────────────────────────────────────────────────────
def _detectar_com_contornos(imagem):
    """
    Detecta a placa analisando formas retangulares na imagem.
    
    Etapas:
      1. Escala de cinza → remove informação de cor desnecessária
      2. Blur → suaviza ruídos para melhorar detecção de bordas
      3. Canny → encontra bordas (transições de claro/escuro)
      4. Contornos → encontra formas fechadas nas bordas
      5. Filtro → mantém apenas retângulos com proporção de placa
    """
    
    # ── Passo 1: Escala de cinza ────────────────────────────
    # Convertemos de 3 canais (BGR) para 1 canal (cinza)
    # Isso simplifica o processamento sem perder informação estrutural
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    
    # ── Passo 2: Redução de ruído (Gaussian Blur) ───────────
    # O blur suaviza a imagem, reduzindo pequenos ruídos que
    # atrapalhariam a detecção de bordas
    # (5, 5) = tamanho do kernel (filtro); deve ser ímpar
    suavizada = cv2.GaussianBlur(cinza, (5, 5), 0)
    
    # ── Passo 3: Detecção de bordas (Canny) ─────────────────
    # O algoritmo de Canny encontra transições bruscas de intensidade
    # 50 = limiar inferior (ignora bordas fracas abaixo disso)
    # 150 = limiar superior (confirma bordas acima disso)
    bordas = cv2.Canny(suavizada, 50, 150)
    
    # ── Passo 4: Dilatar bordas ─────────────────────────────
    # A dilatação "engrossa" as bordas, ajudando a fechar lacunas
    # e formar contornos mais completos
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bordas_dilatadas = cv2.dilate(bordas, kernel, iterations=1)
    
    # ── Passo 5: Encontrar contornos ────────────────────────
    # Contornos são curvas que conectam pontos com a mesma intensidade
    # RETR_EXTERNAL → só contornos externos (sem buracos internos)
    # CHAIN_APPROX_SIMPLE → comprime retas, economizando memória
    contornos, _ = cv2.findContours(
        bordas_dilatadas,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    # ── Passo 6: Filtrar candidatos a placa ─────────────────
    # Ordenamos por área (maiores primeiro) e testamos cada um
    contornos_ordenados = sorted(contornos, key=cv2.contourArea, reverse=True)
    
    for contorno in contornos_ordenados[:20]:  # Testa os 20 maiores
        
        # Aproxima o contorno para um polígono simples
        # epsilon = tolerância de aproximação (2% do perímetro)
        perimetro = cv2.arcLength(contorno, True)
        epsilon = 0.02 * perimetro
        poligono = cv2.approxPolyDP(contorno, epsilon, True)
        
        # Uma placa é basicamente um retângulo → 4 vértices
        if len(poligono) == 4:
            x, y, w, h = cv2.boundingRect(poligono)
            
            # ── Filtro por proporção ───────────────────────
            # Placas brasileiras padrão: ~40cm x 13cm = proporção ~3:1
            # Placas Mercosul: ~40cm x 13cm = mesma proporção
            # Aceitamos entre 2:1 e 6:1 para flexibilidade
            if h == 0:
                continue
            proporcao = w / h
            
            # ── Filtro por tamanho mínimo ──────────────────
            # Placas muito pequenas são difíceis de ler e provavelmente
            # são outros objetos retangulares na imagem
            area = w * h
            area_imagem = imagem.shape[0] * imagem.shape[1]
            
            proporcao_ok = 2.0 <= proporcao <= 6.0
            tamanho_ok = area > (area_imagem * 0.005)  # >0.5% da imagem
            
            if proporcao_ok and tamanho_ok:
                return (x, y, w, h)
    
    return None  # Nenhum candidato adequado encontrado


# ──────────────────────────────────────────────────────────────
# FUNÇÃO AUXILIAR: preprocessar_placa
# Prepara a imagem da placa para melhorar o OCR
# ──────────────────────────────────────────────────────────────
def preprocessar_placa(imagem_placa):
    """
    Aplica pré-processamento na região da placa para melhorar a
    precisão do OCR. Quanto mais clara e contrastada a imagem,
    melhor o OCR consegue ler os caracteres.
    
    Parâmetros:
      imagem_placa : recorte da região da placa
    
    Retorna:
      imagem processada (escala de cinza + binarizada)
    """
    
    # ── Redimensionar ───────────────────────────────────────
    # Aumentar a imagem ajuda o OCR a identificar caracteres pequenos
    # Multiplicamos por 2x para ter mais pixels para trabalhar
    altura, largura = imagem_placa.shape[:2]
    imagem_ampliada = cv2.resize(
        imagem_placa,
        (largura * 2, altura * 2),
        interpolation=cv2.INTER_CUBIC  # Interpolação suave
    )
    
    # ── Escala de cinza ─────────────────────────────────────
    cinza = cv2.cvtColor(imagem_ampliada, cv2.COLOR_BGR2GRAY)
    
    # ── Equalização de histograma ───────────────────────────
    # Melhora o contraste da imagem redistribuindo os valores de cinza
    # Útil quando a placa está em sombra ou superexposta
    equalizada = cv2.equalizeHist(cinza)
    
    # ── Threshold Adaptativo ────────────────────────────────
    # Binariza a imagem (preto e branco) adaptando-se às condições
    # locais de iluminação. Melhor que threshold simples para
    # imagens com iluminação não-uniforme.
    binarizada = cv2.adaptiveThreshold(
        equalizada,
        255,                            # Valor máximo (branco)
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, # Método adaptativo
        cv2.THRESH_BINARY,              # Resultado: preto ou branco
        11,                             # Tamanho da vizinhança
        2                               # Constante subtraída
    )
    
    return binarizada
