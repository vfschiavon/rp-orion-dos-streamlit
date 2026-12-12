# Detecção de ataques DoS em fluxos de rede - Orion 2026

Aplicação Streamlit que compara duas formas de detectar ataques DoS/DDoS em fluxos de rede. Um
modelo **supervisionado** aprende com ataques rotulados e costuma ser muito preciso nos ataques
que já viu. Um modelo **não supervisionado** aprende só o tráfego benigno e marca como ataque o
que foge dele, o que permite detectar ataques novos. O app treina os dois lado a lado, com os
dados que cada abordagem usaria na prática, e os testa no mesmo dia de tráfego.

Projeto final da disciplina 2COP507 - Reconhecimento de Padrões (UEL). Dataset Orion 2026, ORION
Research Group (UEL), *IEEE Access*, DOI
[10.1109/ACCESS.2026.3738009](https://doi.org/10.1109/ACCESS.2026.3738009).

## Como funciona

**Dados.** O app usa uma subamostra estratificada de 180.000 fluxos (60.000 por dia), com as 17
features selecionadas no artigo. Ela já vem no repositório, em `data/processed/`.

| Dia | Conteúdo | Uso |
| --- | --- | --- |
| Dia 2 | Só tráfego benigno | Treino (80%) e calibração do limiar (20%) do não supervisionado |
| Dia 3 | Benigno + DoS (um atacante) | Treino do supervisionado |
| Dia 4 | Benigno + DDoS (quatro atacantes) | Teste dos dois modelos |

Cada modelo ajusta o pré-processamento (`log1p` opcional nas features de cauda longa e
StandardScaler) só nos seus dados de treino. Nada do Dia 4 entra no ajuste.

**Modelos.** Um de cada família é escolhido na barra lateral.

| Modelo | Família | Score |
| --- | --- | --- |
| Random Forest | Supervisionado | P(ataque), média dos votos das árvores |
| XGBoost | Supervisionado | P(ataque), sigmoide da soma das árvores |
| KNN | Supervisionado | P(ataque), voto dos vizinhos mais próximos |
| Isolation Forest | Não supervisionado | Score de anomalia, maior quando o fluxo é isolado com poucos cortes |
| K-means | Não supervisionado | Distância ao centróide benigno mais próximo |

O supervisionado marca como ataque quando P(ataque) > 0,5. O não supervisionado usa como
limiar um percentil dos scores da calibração (padrão 99, cerca de 1% de alarmes falsos).

**Hiperparâmetros.** Cada modelo tem seus controles no expander "Hiperparâmetros" da barra
lateral, como número de árvores, profundidade, k vizinhos, tamanho da subamostra do Isolation
Forest e número de grupos do K-means. O ícone **?** de cada controle explica o efeito e o valor
padrão. O treino só acontece no botão **Treinar**.

**Ataque não visto.** Retira um vetor de ataque (por exemplo, SYN) do treino do supervisionado e
mantém a versão DDoS dele no teste. É onde as abordagens se diferenciam. Com SYN fora do treino,
o Random Forest detecta 77% dos fluxos DDoS SYN, e o Isolation Forest, que nunca viu ataque
nenhum, detecta 100%.

## Abas

- **Dados.** Divisão dos dados, subamostragem por dia e classe, as 17 features e um PCA 2D das
  classes.
- **Resultados.** Métricas no Dia 4 (precisão, recall, F1, FPR, MCC), matriz de confusão
  binária e por classe, curvas precisão × recall e ROC ou raincloud dos scores. Inclui o slider
  do percentil do limiar, a importância das features (RF e XGBoost) e a curva silhouette ×
  k (K-means).
- **Simulador.** Parte de um fluxo típico de uma classe e altera 6 features por sliders. Os dois
  modelos treinados classificam o fluxo editado na hora, que também aparece no plano do PCA.

## Instalação e execução

Requer Python 3.11 ou mais recente.

```bash
git clone https://github.com/vfschiavon/rp-orion-dos-streamlit.git
cd rp-orion-dos-streamlit
python3 -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

O app abre em `http://localhost:8501`. Escolha os modelos na barra lateral e clique em
**Treinar**.

A subamostra pode ser regerada com `python scripts/prepare_data.py`, a partir dos arquivos
brutos dos Dias 2, 3 e 4 colocados em `data/raw/`. Esse passo é opcional.
