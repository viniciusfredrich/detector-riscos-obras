# Detector de riscos em obras

Protótipo acadêmico de visão computacional que analisa a tela em tempo real e destaca pessoas, capacetes e possíveis casos de ausência de capacete.

## Relação com o artigo

O protótipo materializa, em uma demonstração executável, o tema de detecção visual de riscos em canteiros de obras associado ao artigo usado no trabalho da disciplina. O artigo apresenta a motivação e a base conceitual; este código mostra um fluxo prático de captura de imagem, inferência por um modelo ONNX e exibição das detecções.

Este repositório não reproduz os experimentos nem valida os resultados do artigo. O título, os autores e o link do artigo não foram identificados nos arquivos do protótipo; a referência bibliográfica deve ser acrescentada quando esses dados estiverem disponíveis.

## Relação com Engenharia de Software

O exemplo separa responsabilidades em dois módulos: `main.py` cuida da captura e da interface, enquanto `detector.py` prepara as imagens, executa o modelo e interpreta as detecções. As dependências estão declaradas em `requirements.txt`, e o modelo é obtido sob demanda. Essa organização ilustra decomposição, integração de componentes, gestão de dependências e tratamento de entradas e saídas de um sistema.

## Como executar

Requisitos: Python 3.10 ou superior e Windows com uma tela disponível para captura.

```bash
python -m venv .venv
```

Ative o ambiente virtual e instale as dependências:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Inicie o protótipo:

```bash
python main.py
```

O modelo ONNX é baixado automaticamente para `models/` na primeira execução. Pressione `q` para fechar a janela. É necessária conexão com a internet na primeira execução.

## Estrutura

- `main.py`: captura da tela e visualização das caixas de detecção.
- `detector.py`: pré-processamento, inferência ONNX e pós-processamento.
- `requirements.txt`: dependências Python.

## Limitações

É uma demonstração acadêmica, não um sistema de segurança certificado. A captura usa a tela principal e a inferência roda na CPU. A qualidade depende do modelo pré-treinado e das condições da imagem; as detecções não substituem inspeção ou equipamento de proteção.

## Modelo

O arquivo ONNX é baixado de [Construction Site Safety Hazards](https://huggingface.co/constructelligence/construction-site-safety-hazards). Consulte a página do modelo para informações sobre licença, dados e uso.
