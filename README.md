# Detector de riscos em obras

Protótipo acadêmico em Python que usa visão computacional para identificar pessoas, capacetes e possíveis casos de ausência de capacete em imagens de canteiros de obras.

## Relação com o artigo

Este protótipo acompanha o artigo **“Planejamento e Desenvolvimento de um Sistema de Detecção de Equipamentos e Processos por Visão Computacional: uma Aplicação de Scrum e Estimativas Ágeis, com Estudo de Caso na Construção Civil”**. Este repositório reúne a implementação inicial relacionada ao trabalho, em uma estrutura simples para compartilhar o código.

O programa captura a tela, executa um modelo ONNX pré-treinado e exibe as detecções. O protótipo não associa capacetes a pessoas nem substitui inspeção ou equipamento de segurança.

## Executar

Requisitos: Python 3.10 ou superior e Windows.

```bash
python -m venv .venv
```

No PowerShell, ative o ambiente e instale as dependências:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

O modelo é baixado automaticamente na primeira execução. Pressione `q` para fechar a janela.

## Arquivos

- `main.py`: captura da tela e exibição das detecções.
- `detector.py`: preparação das imagens e processamento do modelo.
- `requirements.txt`: bibliotecas necessárias.
