<h1 align="center">🧑‍💻 Eigenfaces: Reconhecimento Facial com Álgebra Linear</h1>

<p align="center">
  Sistema de reconhecimento facial em tempo real baseado em <b>Análise de Componentes Principais (PCA)</b>,<br>
  desenvolvido como projeto da disciplina de <b>Álgebra Linear Computacional</b>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-cv2-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-%C3%81lgebra%20Linear-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Matplotlib-Gr%C3%A1ficos-11557C" alt="Matplotlib">
</p>

<p align="center">
  <img src="EigenFace/Figure_1.png" alt="Galeria das 10 primeiras eigenfaces" width="90%">
</p>

---

## 📖 Sumário

- [Sobre o projeto](#-sobre-o-projeto)
- [Como funciona (a matemática)](#-como-funciona-a-matemática)
- [Estrutura do repositório](#-estrutura-do-repositório)
- [Instalação](#-instalação)
- [Como usar](#-como-usar)
- [Resultados](#-resultados)
- [Parâmetros ajustáveis](#️-parâmetros-ajustáveis)
- [Limitações](#️-limitações)
- [Apresentação e relatório](#-apresentação-e-relatório)

---

## 🎯 Sobre o projeto

O método **Eigenfaces** (Turk & Pentland, 1991) representa rostos como vetores em um espaço de alta dimensão e usa PCA para encontrar uma base reduzida, formada pelas direções de maior variação entre os rostos. Cada vetor dessa base, quando reorganizado como imagem, parece um "rosto fantasma": é uma **eigenface**.

Neste projeto, o PCA é implementado do zero com NumPy (média, centralização, matriz de covariância, autovalores e autovetores). O OpenCV é usado apenas para capturar a webcam e detectar onde está o rosto no quadro.

O sistema tem duas etapas:

1. **Captura** (`capturar_rostos.py`): tira fotos do rosto de uma pessoa pela webcam e monta o banco de imagens.
2. **Treino e reconhecimento** (`EigenFacePCA.py`): calcula as eigenfaces, mede a acurácia e abre a webcam para identificar quem está na frente da câmera, exibindo **"Acesso liberado"** ou **"Acesso negado"**.

---

## 🧮 Como funciona (a matemática)

Cada imagem em escala de cinza de **92 × 112 pixels** vira um vetor de **10.304 dimensões**.

| Etapa | Operação | No código |
|---|---|---|
| 1. Rosto médio | $\boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{x}_i$ | `np.mean(matriz_imagens, axis=0)` |
| 2. Centralização | $X = [\mathbf{x}_1 - \boldsymbol{\mu}, \dots, \mathbf{x}_N - \boldsymbol{\mu}]$ | `matriz_imagens - rosto_medio` |
| 3. Matriz reduzida | $L = X X^T$ (tamanho $N \times N$) | `np.dot(X_centralizado, X_centralizado.T)` |
| 4. Autodecomposição | $L\mathbf{v}_i = \lambda_i \mathbf{v}_i$ | `np.linalg.eigh(C)` |
| 5. Eigenfaces | $\mathbf{u}_i = X^T \mathbf{v}_i \,/\, \lVert X^T \mathbf{v}_i \rVert$ | `np.dot(X_centralizado.T, autovetores_aux)` + normalização |
| 6. Projeção | $\boldsymbol{\omega} = U_k (\mathbf{x} - \boldsymbol{\mu})$ | `projetar_rosto(...)` |
| 7. Classificação | vizinho mais próximo: $\min_j \lVert \boldsymbol{\omega} - \boldsymbol{\omega}_j \rVert$ | `np.linalg.norm(..., axis=1)` + `np.argmin` |

> 💡 **Truque da matriz reduzida:** a covariância "real" $X^T X$ teria 10.304 × 10.304 entradas. Como o número de fotos $N$ é muito menor, calculamos os autovetores de $X X^T$ ($N \times N$) e os levamos de volta ao espaço das imagens multiplicando por $X^T$. Os autovalores não nulos das duas matrizes são os mesmos.

Se a menor distância for menor que o **limiar de aceitação**, o rosto é reconhecido. Caso contrário, é classificado como desconhecido.

---

## 📁 Estrutura do repositório

```
Projeto-Algebra-Linear-Computacional/
├── Apresentação/
│   ├── EigenfacesApresentaçãoFinal.pdf      # Slides da apresentação
│   └── Projeto_EigenFace_AL_Comp_final.pdf  # Relatório final do projeto
├── EigenFace/                               # Galerias de eigenfaces geradas
├── dados/                                   # Gráficos e testes de resultados
├── face_dataset/                            # Banco de rostos (uma pasta por pessoa)
│   ├── Carol/
│   ├── Gui/
│   ├── Marcos_com_Oculos/
│   ├── Marcos_sem_Bigode/
│   ├── Marcos_sem_Oculos/
│   └── Vini_Elias/
├── capturar_rostos.py                       # Captura fotos pela webcam
└── EigenFacePCA.py                          # PCA + avaliação + reconhecimento em tempo real
```

O nome de cada subpasta em `face_dataset/` é usado como o **rótulo** (nome) da pessoa.

---

## 🔧 Instalação

**Pré-requisitos:** Python 3.8 ou superior e uma webcam.

```bash
# 1. Clone o repositório
git clone https://github.com/MarcosCrisp/Projeto-Algebra-Linear-Computacional.git
cd Projeto-Algebra-Linear-Computacional

# 2. (Opcional) Crie um ambiente virtual
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Instale as dependências
pip install opencv-python numpy matplotlib
```

---

## 🚀 Como usar

> ⚠️ Execute os scripts **a partir da pasta raiz do projeto**, porque os caminhos para `face_dataset/` são relativos.

### 1️⃣ Cadastrar um rosto (opcional)

O repositório já vem com um banco de rostos. Para adicionar uma nova pessoa:

```bash
python capturar_rostos.py
```

1. Digite o nome da pessoa no terminal (ele será o nome da pasta em `face_dataset/`).
2. Posicione o rosto em frente à câmera até aparecer o retângulo verde.
3. Pressione **`c`** para começar a capturar. O script salva **80 fotos** em 92 × 112 pixels, escala de cinza.
4. Pressione **`q`** para sair antes do fim, se quiser.

**Dica:** durante a captura, varie um pouco a expressão, a inclinação da cabeça e a iluminação. Isso ajuda o PCA a aprender as variações do rosto.

### 2️⃣ Treinar e reconhecer

```bash
python EigenFacePCA.py
```

O script faz, em ordem:

1. Carrega todas as imagens de `face_dataset/`.
2. Separa **80% para treino** e **20% para teste** em cada pessoa.
3. Calcula o rosto médio e as eigenfaces.
4. Testa a acurácia para cada valor de *k* (número de componentes) e mostra o gráfico. **Feche a janela do gráfico para continuar.**
5. Abre a webcam e passa a reconhecer rostos usando *k* = 60:
   - 🟩 **Verde:** `Acesso liberado: <nome>`
   - 🟥 **Vermelho:** `Acesso negado / Desconhecido`
   - Abaixo do retângulo aparece a distância (`Dist`), útil para calibrar o limiar.
6. Pressione **`q`** para encerrar.

Para ver também o gráfico de variância acumulada e a galeria de eigenfaces, descomente estas linhas em `EigenFacePCA.py`:

```python
#plotar_variancia(autovalores)
#mostrar_eigenfaces(eigenfaces, LARGURA, ALTURA)
```

---

## 📊 Resultados

Com o banco atual (371 imagens de 6 classes: 297 para treino e 74 para teste), a acurácia no conjunto de teste chega a **100% a partir de poucos componentes**:

<p align="center">
  <img src="dados/acur%C3%A1cia%20vs%20n%C3%BAmeros%20de%20componentes%20principais.png" alt="Acurácia vs número de componentes" width="70%">
</p>

No teste ao vivo pela webcam, porém, poucos componentes não bastam. Com *k* = 3 o sistema confunde Marcos com Carol. Com *k* = 60 ele acerta a pessoa:

<table align="center">
  <tr>
    <td align="center"><img src="dados/k3.jpg" alt="k = 3" width="300"><br><b>k = 3</b>: identificação errada</td>
    <td align="center"><img src="dados/k60.jpg" alt="k = 60" width="300"><br><b>k = 60</b>: identificação correta</td>
  </tr>
</table>

O limiar de aceitação também precisa de equilíbrio. Um limiar de 300 é rígido demais e bloqueia uma pessoa cadastrada (distância 2913). Um limiar de 30000 é permissivo demais e libera um rosto coberto pela mão:

<table align="center">
  <tr>
    <td align="center"><img src="dados/aceitacao300.png" alt="Limiar 300" width="300"><br><b>Limiar = 300</b>: rígido demais</td>
    <td align="center"><img src="dados/aceitacao30000.png" alt="Limiar 30000" width="300"><br><b>Limiar = 30000</b>: permissivo demais</td>
  </tr>
</table>

Acessórios influenciam a classe escolhida. Nas imagens abaixo, Marcos aparece sem óculos nas duas, mas em uma é classificado como `Marcos_com_Oculos` e na outra como `Marcos_sem_Oculos`:

<table align="center">
  <tr>
    <td align="center"><img src="dados/marcos%20com%20oculos.png" alt="Classificado como Marcos_com_Oculos" width="300"><br>Classificado como <code>Marcos_com_Oculos</code></td>
    <td align="center"><img src="dados/marcos%20sem%20oculos.png" alt="Classificado como Marcos_sem_Oculos" width="300"><br>Classificado como <code>Marcos_sem_Oculos</code></td>
  </tr>
</table>

---

## ⚙️ Parâmetros ajustáveis

| Parâmetro | Arquivo | Padrão | Descrição |
|---|---|---|---|
| `LARGURA, ALTURA` | ambos | `92, 112` | Tamanho das imagens. Precisa ser igual nos dois scripts. |
| `QUANTIDADE_FOTOS` | `capturar_rostos.py` | `80` | Número de fotos capturadas por pessoa. |
| `proporcao_teste` | `EigenFacePCA.py` | `0.2` | Fração das fotos de cada pessoa usada para teste. |
| `melhor_k` | `EigenFacePCA.py` | `60` | Número de eigenfaces usadas no reconhecimento pela webcam. |
| `LIMIAR_ACEITACAO` | `EigenFacePCA.py` | `3000.0` | Distância máxima para aceitar um rosto. Valores menores deixam o sistema mais rígido. |

**Calibrando o limiar:** rode o reconhecimento, observe o valor `Dist` para pessoas cadastradas e para pessoas desconhecidas, e escolha um valor entre os dois.

---

## ⚠️ Limitações

- O método é sensível a **iluminação**, **pose** e **acessórios** (óculos, bigode, bonés), como mostram as pastas `Marcos_com_Oculos`, `Marcos_sem_Oculos` e `Marcos_sem_Bigode`.
- O limiar de aceitação depende do ambiente e precisa ser calibrado na prática.
- A divisão treino/teste usa a ordem dos arquivos, sem embaralhamento.

---

## 📑 Apresentação e relatório

Os slides e o relatório completo estão na pasta [`Apresentação/`](Apresenta%C3%A7%C3%A3o):

- 📽️ [Slides da apresentação](Apresenta%C3%A7%C3%A3o/EigenfacesApresenta%C3%A7%C3%A3oFinal.pdf)
- 📄 [Relatório final](Apresenta%C3%A7%C3%A3o/Projeto_EigenFace_AL_Comp_final.pdf)

---

## 📚 Referências

- M. Turk e A. Pentland. *Eigenfaces for Recognition*. Journal of Cognitive Neuroscience, 3(1), 1991.
- [Documentação do OpenCV: Haar Cascade](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html)
- [Documentação do NumPy: `numpy.linalg.eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html)
