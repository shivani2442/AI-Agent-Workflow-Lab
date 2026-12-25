# AI Agent Workflow Lab

A collection of three Python notebook workflows for fundraising retrieval, financial analysis, and personalized job outreach. The project uses LangGraph and CrewAI to organize multi-step reasoning and task execution, with Groq-hosted LLaMA 3.3 inference.

## Implemented workflows

### Fundraising intelligence

`Fundraising_LangGraph_Agent.ipynb` loads campaign, census, donor, contact-report, and network CSV data. It converts rows into text, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and stores them in Chroma. A LangGraph workflow retrieves five similar records and passes that context to a Groq model to answer a question.

**Flow:** CSV data → row documents → embeddings → Chroma retrieval → LangGraph reasoning → answer.

Retrieval supports questions about relevant records and campaign characteristics. Five retrieved rows are a sample: they do not establish dataset-wide rankings, totals, causal relationships, or exhaustive donor segments. The prompt asks the model to acknowledge insufficient evidence.

### Job outreach email generation

`Job_Outreach_Email_Agent_(CrewAI_+_Groq).ipynb` uses four CrewAI agents to normalize lead information, analyze a job description, write an email, and score its quality. The writer receives the lead and job task outputs as context. Inputs support formal, friendly, persuasive, conversational, and targeted tones.

**Flow:** lead and job data → lead normalization → job analysis → email draft → quality score.

`run_pipeline(lead_row, job_row, tone="formal")` returns a dictionary containing `email` (`subject_line`, `email_body`), `score` (1–10), and `explanation`. Pydantic schemas validate the draft and scoring output. Missing personal details should remain unknown. The notebook generates drafts; it does not send emails. The optional resume dataset is loaded for exploration and is not passed into this pipeline.

### Financial pattern analysis

`Financial_Pattern_Analysis_Agent.ipynb` loads real and synthetic fundraising CSVs, identifies columns with financial keywords, converts numeric values, and computes descriptive statistics with pandas. A two-node LangGraph workflow supplies the summary to a Groq model for question answering.

**Flow:** CSV data → financial column detection → descriptive statistics → profile node → reasoning node.

The summary supports discussion of distributions and possible patterns. It does not implement a separate clustering or outlier-detection algorithm, and similarly named fields across datasets are not automatically equivalent financial measures.

## Technology

Python, pandas, LangChain integrations, LangGraph, CrewAI, Groq, LLaMA 3.3 (`llama-3.3-70b-versatile`), Chroma, Hugging Face Sentence Transformers, and Pydantic.

## Run locally

Use Python 3.11. Each notebook is independent and should run from its own working directory because the fundraising and outreach notebooks both use folders named `dataset1`, `dataset2`, and `dataset3`.

```bash
git clone https://github.com/shivani2442/AI-Agent-Workflow-Lab.git
cd AI-Agent-Workflow-Lab
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

1. Open one notebook. Run its install cell and restart the kernel if prompted.
2. Configure your own Kaggle credentials before the download cells, using Kaggle's supported authentication setup. Accept any dataset access requirements on Kaggle. Never commit credentials.
3. Set `GROQ_API_KEY` in the notebook kernel environment, or enter your key at the hidden prompt in the notebook. Requests use your Groq account and are subject to its limits.
4. Run cells in order. Downloads and extracted CSVs stay in that notebook's working directory. The embedding model downloads on first use.
5. Check CSV filenames and schemas if a dataset publisher changes them. Restart the kernel before switching between workflows to avoid shared variable names.

You can also run each notebook separately in Google Colab with the same credentials and dataset prerequisites. Dataset downloads, model downloads, and Groq inference require network access. Review the records you send to the model and use data you are permitted to process.

## Datasets

Data is downloaded by the notebooks and is not redistributed here.

| Notebook | Kaggle dataset identifiers |
| --- | --- |
| Fundraising intelligence | `michaelpawlus/fundraising-data`, `preethamgouda/campaign-data`, `nancyalaswad90/finding-donors-for-charityml` |
| Job outreach | `rockbottom73/leads-dataset`, `kshitizregmi/jobs-and-job-description`, `gauravduttakiit/resume-dataset` (optional, not used in generation) |
| Financial analysis | `michaelpawlus/fundraising-data`, `startificial/synthetic-fundraising-opportunities` |

Each dataset remains subject to its source terms. The notebooks expect the original CSV names and column schemas.

## Validation and limitations

The project is a notebook implementation of multi-step agents and retrieval-augmented generation. Four automated offline checks cover notebook syntax, multi-source document ingestion, Chroma retrieval with deterministic test embeddings, LangGraph control flow, CrewAI input interpolation, structured output, and financial preprocessing using small fixtures and stubbed model responses. These checks do not measure real-model answer quality.

Run the offline checks after installing dependencies:

```bash
python -m unittest discover -s tests -v
```

Direct dependency versions are pinned to the environment used for these checks. Each notebook also pins its own workflow dependencies. Live Kaggle downloads and Groq inference require your own valid credentials. No latency benchmark or quantitative accuracy improvement is included. Generated insights and outreach drafts require review.
