"""Offline regression checks of notebook code with fixture data and stub LLMs."""
import ast
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def cells(name):
    return [''.join(c['source']) for c in json.loads((ROOT / name).read_text())['cells'] if c['cell_type'] == 'code']


class StubChat:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt):
        from langchain_core.messages import AIMessage
        self.prompts.append(prompt)
        return AIMessage(content='Fixture answer based on supplied context.')


class WorkflowTests(unittest.TestCase):
    def test_notebook_syntax_and_publication_hygiene(self):
        import nbformat
        for path in ROOT.glob('*.ipynb'):
            nb = nbformat.read(path, as_version=4)
            nbformat.validate(nb)
            for cell in nb.cells:
                if cell.cell_type == 'code':
                    self.assertEqual(cell.outputs, [])
                    self.assertIsNone(cell.execution_count)
                    code = '\n'.join(line for line in cell.source.splitlines() if not line.startswith(('%', '!')))
                    ast.parse(code)
                self.assertNotRegex(cell.source, r'gsk_[A-Za-z0-9]{20,}')
                self.assertNotIn('/content/', cell.source)

    def test_multisource_documents_and_retrieval_graph(self):
        import pandas as pd
        from langchain_core.embeddings import Embeddings
        from langchain_chroma import Chroma
        from langchain_core.messages import HumanMessage
        code = cells('Fundraising_LangGraph_Agent.ipynb')
        campaign = {'CampaignID': 1, 'GoalAmount': 10, 'RaisedAmount': 20, 'DurationDays': 30,
                    'NumBackers': 4, 'Category': 'health', 'LaunchMonth': 1, 'Country': 'US',
                    'Currency': 'USD', 'OwnerExperience': 2, 'VideoIncluded': True,
                    'SocialMediaPresence': True, 'NumUpdates': 3, 'IsSuccessful': True}
        env = {'df1': pd.DataFrame([campaign])}
        for name, label in [('df2', 'Census'), ('df3_1', 'Contact'), ('df3_2', 'Donor'), ('df3_3', 'Network')]:
            env[name] = pd.DataFrame([{'fixture': label}])
        exec(code[7], env)
        self.assertEqual(len(env['all_docs']), 5)
        self.assertTrue(any('Donor' in d for d in env['all_docs']))

        class TestEmbeddings(Embeddings):
            def embed_documents(self, texts):
                return [[float('donor' in t.lower()), float('campaign' in t.lower()), 1.0] for t in texts]
            def embed_query(self, text):
                return self.embed_documents([text])[0]

        db = Chroma(collection_name='fixture_fundraising', embedding_function=TestEmbeddings())
        try:
            db.add_texts(env['all_docs'])
            env.update(db=db, llm=StubChat())
            exec(code[10], env)
            exec(code[11], env)
            result = env['final_graph'].invoke(env['AgentState'](messages=[HumanMessage(content='Donor?')]))
            self.assertEqual(len(result['retrieved_docs']), 5)
            self.assertIn('Donor', env['llm'].prompts[0])
            self.assertEqual(result['messages'][-1].content, 'Fixture answer based on supplied context.')
        finally:
            db.delete_collection()

    def test_financial_preprocessing_and_graph(self):
        import pandas as pd
        code = cells('Financial_Pattern_Analysis_Agent.ipynb')
        env = {'pd': pd, 'donor_df': pd.DataFrame({'GiftAmount': ['$1,000', '250', 'bad'], 'GiftType': ['cash']*3, 'Total_Days': [1, 2, 3], 'TotalGiving': [10, 20, 30]}),
               'synthetic_financial_df': pd.DataFrame({'total_raised': ['500', '1500'], 'name': ['x', 'y']})}
        exec(code[7], env)
        self.assertEqual(env['donor_fin_cols'], ['GiftAmount', 'TotalGiving'])
        self.assertEqual(env['donor_df']['GiftAmount'].sum(), 1250)
        env['display'] = lambda value: None
        exec(code[8], env)
        exec(code[10], env)
        self.assertIn('1250', str(env['donor_df']['GiftAmount'].sum()))
        env['llm'] = StubChat()
        exec(code[12], env)
        exec(code[13], env)
        self.assertIn('Fixture answer', env['ask_financial_agent']('Compare the summaries'))
        self.assertIn('Real Donor Dataset', env['llm'].prompts[0])
        missing = {'donor_df': None, 'synthetic_dfs': {}}
        with self.assertRaisesRegex(ValueError, 'not found'):
            exec(code[6], missing)

    def test_outreach_interpolation_context_and_structured_result(self):
        # Keep library caches and credential-store initialization inside a disposable test directory.
        with tempfile.TemporaryDirectory() as temp:
            original = os.path.expanduser
            expand = lambda p: temp + p[1:] if p.startswith('~/') else original(p)
            with patch('os.path.expanduser', expand), patch.dict(os.environ, {
                'CREWAI_STORAGE_DIR': str(Path(temp)/'crew'), 'CREWAI_TRACING_ENABLED': 'false',
                'OTEL_SDK_DISABLED': 'true', 'GROQ_API_KEY': 'offline-test-placeholder'}):
                from crewai import BaseLLM

                class StubCrewLLM(BaseLLM):
                    calls: list = []
                    def call(self, messages, **kwargs):
                        text = str(messages)
                        self.calls.append(text)
                        if 'Score 1' in text:
                            return 'Final Answer: {"score": 8, "explanation": "Fixture score"}'
                        if 'subject line' in text:
                            return 'Final Answer: {"subject_line": "Data role", "email_body": "Hello Fixture Person"}'
                        if 'job_title' in text:
                            return 'Final Answer: {"job_title": "Fixture Analyst", "company": "Example", "top_skills_requested": ["SQL"], "responsibilities_summary": "Analysis"}'
                        return 'Final Answer: {"name": "Fixture Person", "email": "unknown", "company": "Example", "role": "Analyst", "bio": "unknown"}'

                code = cells('Job_Outreach_Email_Agent_(CrewAI_+_Groq).ipynb')
                env = {'os': os}
                exec(code[8], env)
                env['groq_llm'] = StubCrewLLM(model='offline-stub')
                exec(code[9], env)
                exec(code[10], env)
                exec(code[11], env)
                env['email_crewai'].verbose = False
                exec(code[12], env)
                result = env['run_pipeline']({'name': 'Fixture Person'}, {'title': 'Fixture Analyst'}, 'friendly')
                self.assertEqual(result['score'], 8)
                self.assertIn('subject_line', result['email'])
                tasks = env['email_crewai'].tasks
                self.assertIn('Fixture Person', tasks[0].description)
                self.assertNotIn('{lead_data}', tasks[0].description)
                self.assertIn('friendly', tasks[2].description)
                self.assertIn('friendly', tasks[3].description)
                self.assertGreaterEqual(len(env['groq_llm'].calls), 4)
                with self.assertRaises(ValueError):
                    env['run_pipeline']({}, {'title': 'Analyst'})
                with self.assertRaises(ValueError):
                    env['EmailScore'](score=11, explanation='Invalid')


if __name__ == '__main__':
    unittest.main()
