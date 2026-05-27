# 🚗 LPR — Leitura Automática de Placas

### *Sistema Web com Python + OpenCV + EasyOCR + Streamlit*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7%2B-orange)

> Faça upload de uma foto de veículo e o sistema detecta e lê a placa automaticamente — tudo no navegador, sem instalar nada.

-----

## ✨ Funcionalidades

- 📸 **Upload de imagem** — JPG, PNG, WEBP
- 🔍 **Detecção automática** da região da placa (Haar Cascade + contornos)
- 📖 **OCR inteligente** com EasyOCR (deep learning)
- 🔬 **Visualização do pré-processamento** (modo educacional)
- 📋 **Histórico da sessão** com métricas
- ⬇️ **Exportação** em CSV e JSON
- 🌙 **Tema escuro** com interface moderna

-----

## 🚀 Deploy no Streamlit Cloud (gratuito)

### Passo 1 — Suba no GitHub

```bash
git init
git add .
git commit -m "feat: LPR web app"
git remote add origin https://github.com/SEU-USUARIO/lpr-placas.git
git push -u origin main
```

### Passo 2 — Deploy no Streamlit Cloud

1. Acesse **[share.streamlit.io](https://share.streamlit.io)**
1. Faça login com sua conta GitHub
1. Clique em **“New app”**
1. Selecione seu repositório
1. Arquivo principal: **`app.py`**
1. Clique em **“Deploy!”**

Pronto! Em ~5 minutos seu app estará online com uma URL pública.

> ⏳ O primeiro deploy demora mais porque o Streamlit Cloud precisa baixar os modelos do EasyOCR (~200MB).

-----

## 💻 Rodar Localmente

```bash
# 1. Clone o repositório
git clone https://github.com/SEU-USUARIO/lpr-placas.git
cd lpr-placas

# 2. Crie um ambiente virtual (recomendado)
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Rode o app
streamlit run app.py
```

Acesse em: **<http://localhost:8501>**

-----

## 📁 Estrutura do Projeto

```
lpr-placas/
│
├── app.py           # 🎯 Interface web Streamlit (ponto de entrada)
├── detector.py      # 🔍 Detecção da placa na imagem
├── ocr.py           # 📖 Extração de texto com OCR
├── utils.py         # 🔧 Funções auxiliares (salvar, formatar)
│
├── .streamlit/
│   └── config.toml  # ⚙️ Configuração do Streamlit (tema, limites)
│
├── requirements.txt # 📦 Dependências
├── .gitignore       # 🚫 Arquivos ignorados pelo Git
└── README.md        # 📚 Esta documentação
```

-----

## 🧠 Como Funciona

```
📸 Upload da Imagem
        │
        ▼
┌─────────────────────┐
│  Pré-processamento  │  Cinza → Blur → Equalização → Threshold
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Detecção da Placa  │  Haar Cascade → ou → Análise de Contornos
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  OCR (EasyOCR)      │  Deep Learning → lê os caracteres
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Limpeza do Texto   │  Remove ruídos, corrige O↔0, I↔1
└─────────────────────┘
        │
        ▼
📋 Exibe resultado + salva no histórico
```

-----

## 📸 Dicas para Melhores Resultados

|✅ Bom                  |❌ Ruim                        |
|-----------------------|------------------------------|
|Foto frontal do veículo|Foto de lado ou em ângulo     |
|Boa iluminação         |Sombras fortes ou contra-luz  |
|Placa visível e limpa  |Placa coberta ou suja         |
|Alta resolução (≥640px)|Imagem borrada ou pixelada    |
|Fundo contrastante     |Placa com cor similar ao carro|

-----

## 🛠️ Tecnologias

|Biblioteca   |Versão|Para que serve         |
|-------------|------|-----------------------|
|**Streamlit**|≥1.35 |Interface web          |
|**OpenCV**   |≥4.8  |Visão computacional    |
|**EasyOCR**  |≥1.7  |Reconhecimento de texto|
|**NumPy**    |≥1.24 |Operações em pixels    |
|**Pillow**   |≥10.0 |Conversão de imagens   |
|**Pandas**   |≥2.0  |Tabela do histórico    |

-----

## 🔧 Possíveis Melhorias

- [ ] Suporte a vídeo/webcam via `streamlit-webrtc`
- [ ] Modelo YOLO treinado para placas brasileiras
- [ ] Banco de dados SQLite para persistência entre sessões
- [ ] Autenticação de usuários
- [ ] Busca por placa no histórico
- [ ] API REST com FastAPI para integração

-----

## 📄 Licença

Projeto educacional de uso livre. Estude, modifique e evolua!

-----

*Feito com ❤️ — Python + OpenCV + EasyOCR + Streamlit*