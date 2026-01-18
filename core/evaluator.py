import json
import pandas as pd
from .ollama_client import get_llm

class EvaluationModule:
    def __init__(self):
        self.judge = get_llm()

    def generate_qa_pair(self, doc):
            prompt = f"Create a Question and Answer based on this text. Return ONLY JSON: {{\"q\": \"...\", \"a\": \"...\"}}\n\nText: {doc.page_content}"# {doc.page_content[:1000]}"
            try:
                res = self.judge.invoke(prompt)
                return json.loads(res)
            except:
                return None
            
    def evaluate_answer(self, question, ground_truth, model_answer):
            prompt = f"""
            Score the answer from 0 to 10 based on correctness compared to ground truth.
            Question: {question}
            Ground Truth: {ground_truth}
            Student Answer: {model_answer}
            Return ONLY a number.
            """
            try:
                score = self.judge.invoke(prompt)
                return int(''.join(filter(str.isdigit, score)))
            except:
                return 0