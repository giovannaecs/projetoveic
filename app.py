"""
╔══════════════════════════════════════════════════════════════╗
║          SISTEMA LPR — INTERFACE WEB (app.py)               ║
║          Streamlit App — Leitura de Placas Online            ║
╚══════════════════════════════════════════════════════════════╝

Este é o arquivo principal da versão web do sistema LPR.
Usa Streamlit para criar a interface sem precisar de HTML/CSS/JS.

Para rodar localmente:
    streamlit run app.py

Para deploy no Streamlit Cloud:
    1. Suba este repositório no GitHub
    2. Acesse share.streamlit.io
    3. Conecte o repositório e aponte para este arquivo
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime
import io
import os
import json
import base64

# Importa nossos módulos de LPR
from detector import detectar_placa, preprocessar_placa
from ocr import extrair_texto, MOTOR_OCR
from utils import salvar_resultado, criar_pastas

# ──────────────────────────────────────────────────────────────
# CONFIGURAÇÃO DA PÁGINA
# Deve ser o primeiro comando Streamlit do script
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LPR — Leitura de Placas",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────
# CSS PERSONALIZADO
# Estilo visual da aplicação
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    /* Reset e variáveis */
    :root {
        --verde:    #00e676;
        --amarelo:  #ffd600;
        --cinza1:   #0d1117;
        --cinza2:   #161b22;
        --cinza3:   #21262d;
        --cinza4:   #30363d;
        --texto:    #e6edf3;
        --subtexto: #8b949e;
    }

    /* Fundo geral */
    .stApp {
        background-color: var(--cinza1);
        font-family: 'Syne', sans-serif;
    }

    /* Esconde elementos padrão do Streamlit */
    #MainMenu, footer, header { visibility: hidden; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--cinza2);
        border-right: 1px solid var(--cinza4);
    }

    /* Cards */
    .card {
        background: var(--cinza2);
        border: 1px solid var(--cinza4);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Placa detectada */
    .placa-box {
        background: var(--cinza1);
        border: 2px solid var(--verde);
        border-radius: 8px;
        padding: 1.2rem 2rem;
        text-align: center;
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.8rem;
        font-weight: 700;
        color: var(--verde);
        letter-spacing: 0.15em;
        box-shadow: 0 0 30px rgba(0,230,118,0.15);
        margin: 1rem 0;
    }

    .placa-falhou {
        border-color: #f97316;
        color: #f97316;
        box-shadow: 0 0 30px rgba(249,115,22,0.12);
    }

    /* Badge de status */
    .badge-ok {
        display: inline-block;
        background: rgba(0,230,118,0.12);
        color: var(--verde);
        border: 1px solid var(--verde);
        border-radius: 20px;
        padding: 0.2rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .badge-warn {
        background: rgba(255,214,0,0.12);
        color: var(--amarelo);
        border-color: var(--amarelo);
    }
    .badge-err {
        background: rgba(249,115,22,0.12);
        color: #f97316;
        border-color: #f97316;
    }

    /* Título principal */
    .titulo-hero {
        font-family: 'Syne', sans-serif;
        font-size: 2.4rem;
        font-weight: 800;
        color: var(--texto);
        line-height: 1.1;
        margin: 0;
    }
    .titulo-accent {
        color: var(--verde);
    }
    .subtitulo {
        color: var(--subtexto);
        font-size: 0.95rem;
        margin-top: 0.4rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Divisor */
    .divisor {
        border: none;
        border-top: 1px solid var(--cinza4);
        margin: 1.5rem 0;
    }

    /* Métricas personalizadas */
    .metrica {
        background: var(--cinza3);
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metrica-valor {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--verde);
    }
    .metrica-label {
        font-size: 0.75rem;
        color: var(--subtexto);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 0.2rem;
    }

    /* Etapas do pipeline */
    .etapa {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        margin-bottom: 0.8rem;
    }
    .etapa-num {
        background: var(--cinza4);
        color: var(--verde);
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        font-size: 0.75rem;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
    }
    .etapa-texto {
        color: var(--subtexto);
        font-size: 0.88rem;
        line-height: 1.5;
    }
    .etapa-titulo {
        color: var(--texto);
        font-weight: 700;
        font-size: 0.9rem;
    }

    /* Tabela histórico */
    .stDataFrame {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Upload area */
    [data-testid="stFileUploader"] {
        background: var(--cinza3);
        border: 1px dashed var(--cinza4);
        border-radius: 12px;
    }

    /* Botões */
    .stButton > button {
        background: var(--verde) !important;
        color: #000 !important;
        font-weight: 700 !important;
        font-family: 'Syne', sans-serif !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        width: 100%;
    }
    .stButton > button:hover {
        background: #00c853 !important;
        transform: translateY(-1px);
    }

    /* Timestamp */
    .timestamp {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: var(--subtexto);
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# FUNÇÕES AUXILIARES
# ──────────────────────────────────────────────────────────────

def pil_para_bgr(imagem_pil):
    """Converte imagem PIL (RGB) para array OpenCV (BGR)."""
    imagem_rgb = np.array(imagem_pil)
    return cv2.cvtColor(imagem_rgb, cv2.COLOR_RGB2BGR)


def bgr_para_pil(imagem_bgr):
    """Converte array OpenCV (BGR) para imagem PIL (RGB)."""
    imagem_rgb = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(imagem_rgb)


def processar_imagem_web(imagem_bgr):
    """
    Executa o pipeline LPR completo em uma imagem.
    Retorna: (imagem_anotada, texto_placa, detalhes)
    """
    detalhes = {
        "detectada": False,
        "texto": None,
        "confianca": None,
        "regiao": None,
        "preprocessada": None,
    }

    # Etapa 1: Detectar região da placa
    regiao = detectar_placa(imagem_bgr)

    if regiao is None:
        return imagem_bgr, None, detalhes

    x, y, w, h = regiao
    detalhes["detectada"] = True
    detalhes["regiao"] = regiao

    # Etapa 2: Recortar placa
    margem = 5
    y1 = max(0, y - margem)
    y2 = min(imagem_bgr.shape[0], y + h + margem)
    x1 = max(0, x - margem)
    x2 = min(imagem_bgr.shape[1], x + w + margem)
    recorte = imagem_bgr[y1:y2, x1:x2]

    # Etapa 3: Pré-processar para exibição
    preprocessada = preprocessar_placa(recorte)
    detalhes["preprocessada"] = preprocessada

    # Etapa 4: OCR
    texto = extrair_texto(recorte)
    detalhes["texto"] = texto

    # Etapa 5: Anotar imagem
    imagem_anotada = imagem_bgr.copy()

    if texto:
        cor = (0, 230, 118)  # Verde
        cv2.rectangle(imagem_anotada, (x, y), (x + w, y + h), cor, 3)
        # Fundo para o texto
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
        cv2.rectangle(imagem_anotada, (x, y - th - 20), (x + tw + 12, y), (0, 0, 0), -1)
        cv2.putText(imagem_anotada, texto, (x + 6, y - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, cor, 2)
    else:
        cor = (249, 115, 22)  # Laranja
        cv2.rectangle(imagem_anotada, (x, y), (x + w, y + h), cor, 3)
        cv2.putText(imagem_anotada, "Leitura falhou", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)

    return imagem_anotada, texto, detalhes


def carregar_historico():
    """Carrega o histórico de leituras do session_state."""
    if "historico" not in st.session_state:
        st.session_state.historico = []
    return st.session_state.historico


def adicionar_ao_historico(placa):
    """Adiciona uma leitura ao histórico da sessão."""
    historico = carregar_historico()
    historico.append({
        "placa": placa,
        "data_hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    st.session_state.historico = historico


def gerar_csv_download(historico):
    """Gera o conteúdo CSV para download."""
    if not historico:
        return ""
    df = pd.DataFrame(historico)
    return df.to_csv(index=False).encode("utf-8")


def gerar_json_download(historico):
    """Gera o conteúdo JSON para download."""
    return json.dumps(historico, indent=2, ensure_ascii=False).encode("utf-8")


# ──────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1.5rem 0;">
        <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:1.3rem; color:#e6edf3;">
            🚗 LPR System
        </div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#8b949e; margin-top:4px;">
            v1.0 · Projeto Educacional
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Status do OCR
    if MOTOR_OCR == "easyocr":
        st.markdown('<span class="badge-ok badge">✔ EasyOCR ativo</span>', unsafe_allow_html=True)
    elif MOTOR_OCR == "tesseract":
        st.markdown('<span class="badge-ok badge">✔ Tesseract ativo</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-err badge">✗ Nenhum OCR</span>', unsafe_allow_html=True)
        st.warning("Instale EasyOCR: `pip install easyocr`")

    st.markdown("<hr class='divisor'>", unsafe_allow_html=True)

    # Navegação
    st.markdown("**Navegação**")
    pagina = st.radio(
        "",
        ["🔍 Detectar Placa", "📋 Histórico", "ℹ️ Como funciona"],
        label_visibility="collapsed"
    )

    st.markdown("<hr class='divisor'>", unsafe_allow_html=True)

    # Métricas da sessão
    historico = carregar_historico()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metrica">
            <div class="metrica-valor">{len(historico)}</div>
            <div class="metrica-label">Leituras</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        placas_unicas = len(set(h["placa"] for h in historico)) if historico else 0
        st.markdown(f"""
        <div class="metrica">
            <div class="metrica-valor">{placas_unicas}</div>
            <div class="metrica-label">Únicas</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='divisor'>", unsafe_allow_html=True)

    # Links
    st.markdown("""
    <div style="font-size:0.8rem; color:#8b949e;">
        <div style="margin-bottom:6px;">
            <a href="https://github.com" target="_blank" style="color:#8b949e; text-decoration:none;">
                ⭐ Ver no GitHub
            </a>
        </div>
        <div>
            <a href="https://docs.streamlit.io" target="_blank" style="color:#8b949e; text-decoration:none;">
                📚 Docs Streamlit
            </a>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# PÁGINA 1: DETECTAR PLACA
# ──────────────────────────────────────────────────────────────
if pagina == "🔍 Detectar Placa":

    # Cabeçalho
    st.markdown("""
    <div style="margin-bottom: 2rem;">
        <h1 class="titulo-hero">
            Leitura <span class="titulo-accent">Automática</span><br>de Placas
        </h1>
        <p class="subtitulo">// Upload de imagem → Detecção → OCR → Registro</p>
    </div>
    """, unsafe_allow_html=True)

    # Upload
    col_upload, col_resultado = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📤 Enviar Imagem**")
        arquivo = st.file_uploader(
            "Arraste ou clique para selecionar",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if arquivo:
            imagem_pil = Image.open(arquivo)
            st.image(imagem_pil, caption="Imagem original", use_container_width=True)

            # Info da imagem
            st.markdown(f"""
            <div style="margin-top:0.5rem;">
                <span class="timestamp">
                    {arquivo.name} · {imagem_pil.width}×{imagem_pil.height}px
                </span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # Botão processar
        if arquivo:
            processar = st.button("🔍 Detectar Placa", use_container_width=True)
        else:
            st.info("👆 Envie uma imagem para começar")
            processar = False

    with col_resultado:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**📊 Resultado**")

        if arquivo and processar:
            with st.spinner("Processando..."):
                # Converte e processa
                imagem_bgr = pil_para_bgr(imagem_pil)
                imagem_anotada, texto, detalhes = processar_imagem_web(imagem_bgr)

            # Exibe imagem anotada
            st.image(bgr_para_pil(imagem_anotada), caption="Resultado", use_container_width=True)

            st.markdown("<hr class='divisor'>", unsafe_allow_html=True)

            # Placa detectada
            if texto:
                st.markdown(f'<div class="placa-box">{texto}</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div style="text-align:center;">
                    <span class="badge-ok badge">✔ PLACA LIDA</span>
                    &nbsp;
                    <span class="timestamp">{datetime.now().strftime("%d/%m/%Y %H:%M:%S")}</span>
                </div>
                """, unsafe_allow_html=True)
                adicionar_ao_historico(texto)
                st.success(f"Placa registrada: **{texto}**")

            elif detalhes["detectada"]:
                st.markdown('<div class="placa-box placa-falhou">OCR FALHOU</div>', unsafe_allow_html=True)
                st.markdown('<span class="badge-warn badge">⚠ Região detectada, texto ilegível</span>', unsafe_allow_html=True)
                st.warning("A placa foi encontrada visualmente, mas o texto não pôde ser lido. Tente uma imagem com melhor resolução.")

            else:
                st.markdown('<div class="placa-box placa-falhou">NÃO DETECTADA</div>', unsafe_allow_html=True)
                st.error("Nenhuma placa encontrada nesta imagem.")
                st.markdown("""
                **Dicas para melhorar:**
                - Use imagem frontal do veículo
                - Boa iluminação, sem reflexos
                - Placa visível e não obstruída
                - Resolução mínima 640×480px
                """)

            # Pré-processamento (debug educacional)
            if detalhes["preprocessada"] is not None:
                with st.expander("🔬 Ver pré-processamento (educacional)"):
                    st.image(
                        detalhes["preprocessada"],
                        caption="Imagem após pré-processamento (input do OCR)",
                        use_container_width=True,
                        clamp=True
                    )
                    st.caption("Escala de cinza + equalização + threshold adaptativo")

        else:
            st.markdown("""
            <div style="text-align:center; padding: 3rem 1rem; color: #8b949e;">
                <div style="font-size:3rem; margin-bottom:1rem;">🔍</div>
                <div style="font-size:0.9rem;">
                    Envie uma imagem e clique em<br>
                    <strong style="color:#e6edf3;">Detectar Placa</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# PÁGINA 2: HISTÓRICO
# ──────────────────────────────────────────────────────────────
elif pagina == "📋 Histórico":

    st.markdown("""
    <div style="margin-bottom: 2rem;">
        <h1 class="titulo-hero">
            Histórico de <span class="titulo-accent">Leituras</span>
        </h1>
        <p class="subtitulo">// Registros da sessão atual</p>
    </div>
    """, unsafe_allow_html=True)

    historico = carregar_historico()

    if not historico:
        st.markdown("""
        <div class="card" style="text-align:center; padding: 3rem;">
            <div style="font-size:3rem; margin-bottom:1rem;">📋</div>
            <div style="color:#8b949e;">
                Nenhuma placa detectada ainda nesta sessão.<br>
                Vá para <strong style="color:#e6edf3;">Detectar Placa</strong> e processe uma imagem.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Métricas gerais
        df = pd.DataFrame(historico)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div class="metrica-valor" style="font-family:'JetBrains Mono',monospace; font-size:2rem; color:#00e676;">{len(historico)}</div>
                <div class="metrica-label">Total de Leituras</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            unicas = df["placa"].nunique()
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div class="metrica-valor" style="font-family:'JetBrains Mono',monospace; font-size:2rem; color:#ffd600;">{unicas}</div>
                <div class="metrica-label">Placas Únicas</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            ultima = df["data_hora"].iloc[-1] if not df.empty else "—"
            st.markdown(f"""
            <div class="card" style="text-align:center;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#00e676; font-weight:700;">{ultima}</div>
                <div class="metrica-label">Última Leitura</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Tabela
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("**Registros da Sessão**")
        df_exibir = df.copy()
        df_exibir.index = range(1, len(df_exibir) + 1)
        df_exibir.columns = ["Placa", "Data/Hora"]
        st.dataframe(df_exibir, use_container_width=True, height=300)
        st.markdown('</div>', unsafe_allow_html=True)

        # Downloads
        st.markdown("**⬇️ Exportar Dados**")
        col_csv, col_json, col_limpar = st.columns(3)

        with col_csv:
            st.download_button(
                label="📥 Baixar CSV",
                data=gerar_csv_download(historico),
                file_name=f"leituras_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col_json:
            st.download_button(
                label="📥 Baixar JSON",
                data=gerar_json_download(historico),
                file_name=f"leituras_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )

        with col_limpar:
            if st.button("🗑️ Limpar Histórico", use_container_width=True):
                st.session_state.historico = []
                st.rerun()


# ──────────────────────────────────────────────────────────────
# PÁGINA 3: COMO FUNCIONA
# ──────────────────────────────────────────────────────────────
elif pagina == "ℹ️ Como funciona":

    st.markdown("""
    <div style="margin-bottom: 2rem;">
        <h1 class="titulo-hero">
            Como <span class="titulo-accent">Funciona</span>
        </h1>
        <p class="subtitulo">// Entenda cada etapa do pipeline LPR</p>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown("""
        <div class="card">
            <div style="font-weight:700; color:#e6edf3; margin-bottom:1rem;">🔄 Pipeline de Processamento</div>

            <div class="etapa">
                <div class="etapa-num">1</div>
                <div>
                    <div class="etapa-titulo">Receber Imagem</div>
                    <div class="etapa-texto">O usuário envia uma foto de um veículo (.jpg, .png). A imagem é carregada pelo OpenCV como uma matriz de pixels no formato BGR.</div>
                </div>
            </div>

            <div class="etapa">
                <div class="etapa-num">2</div>
                <div>
                    <div class="etapa-titulo">Pré-processamento</div>
                    <div class="etapa-texto">Conversão para escala de cinza → Suavização com Gaussian Blur → Equalização de histograma para melhorar contraste.</div>
                </div>
            </div>

            <div class="etapa">
                <div class="etapa-num">3</div>
                <div>
                    <div class="etapa-titulo">Detecção da Placa</div>
                    <div class="etapa-texto">Usamos o Haar Cascade do OpenCV (modelo pré-treinado) para localizar a região da placa. Fallback: análise de contornos com proporção retangular ~3:1.</div>
                </div>
            </div>

            <div class="etapa">
                <div class="etapa-num">4</div>
                <div>
                    <div class="etapa-titulo">OCR — Leitura do Texto</div>
                    <div class="etapa-texto">EasyOCR aplica redes neurais para reconhecer os caracteres. O texto passa por limpeza: remove símbolos, corrige O↔0, I↔1, S↔5.</div>
                </div>
            </div>

            <div class="etapa">
                <div class="etapa-num">5</div>
                <div>
                    <div class="etapa-titulo">Registro</div>
                    <div class="etapa-texto">A placa é salva com timestamp no histórico da sessão. Pode ser exportado em CSV ou JSON ao final.</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="card">
            <div style="font-weight:700; color:#e6edf3; margin-bottom:1rem;">📚 Tecnologias Usadas</div>

            <div style="margin-bottom: 1.2rem;">
                <div style="color:#00e676; font-weight:700; font-size:0.9rem;">OpenCV</div>
                <div style="color:#8b949e; font-size:0.85rem; margin-top:2px;">Visão computacional: leitura de imagens, detecção de bordas, contornos, Haar Cascade, desenho de anotações.</div>
            </div>

            <div style="margin-bottom: 1.2rem;">
                <div style="color:#00e676; font-weight:700; font-size:0.9rem;">EasyOCR</div>
                <div style="color:#8b949e; font-size:0.85rem; margin-top:2px;">OCR baseado em deep learning (CRAFT + CRNN). Reconhece caracteres em imagens com boa precisão mesmo sem perfeita iluminação.</div>
            </div>

            <div style="margin-bottom: 1.2rem;">
                <div style="color:#00e676; font-weight:700; font-size:0.9rem;">NumPy</div>
                <div style="color:#8b949e; font-size:0.85rem; margin-top:2px;">Imagens são arrays NumPy. Toda operação de pixel (crop, resize, threshold) usa operações vetorizadas NumPy por baixo dos panos.</div>
            </div>

            <div style="margin-bottom: 1.2rem;">
                <div style="color:#00e676; font-weight:700; font-size:0.9rem;">Streamlit</div>
                <div style="color:#8b949e; font-size:0.85rem; margin-top:2px;">Framework Python para criar apps web interativos sem HTML/CSS/JS. Deploy gratuito no Streamlit Cloud conectando ao GitHub.</div>
            </div>
        </div>

        <div class="card">
            <div style="font-weight:700; color:#e6edf3; margin-bottom:1rem;">🇧🇷 Padrões de Placas</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#8b949e; line-height:2;">
                <span style="color:#00e676;">Antigo</span>&nbsp;&nbsp;: ABC-1234<br>
                <span style="color:#ffd600;">Mercosul</span>: ABC1D23<br>
                <span style="color:#8b949e;">Formato&nbsp;</span>: 3 letras + híbrido<br>
                <span style="color:#8b949e;">Tamanho&nbsp;</span>: ~40cm × 13cm
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Limitações
    st.markdown("""
    <div class="card" style="margin-top:1rem;">
        <div style="font-weight:700; color:#e6edf3; margin-bottom:0.8rem;">⚠️ Limitações deste Projeto Educacional</div>
        <div style="color:#8b949e; font-size:0.88rem; line-height:1.8;">
            Este projeto tem fins <strong style="color:#e6edf3;">didáticos</strong>. Para produção, considere:
            modelos YOLO treinados especificamente para placas brasileiras,
            APIs especializadas como Plate Recognizer ou OpenALPR,
            banco de dados em vez de CSV/JSON,
            e tratamento de múltiplos veículos por imagem.
        </div>
    </div>
    """, unsafe_allow_html=True)
