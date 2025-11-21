from typing import Dict, List

from datasets import Dataset
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper as RagasLangchainEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from .utils import EMBEDDING_MODEL_NAME


class RagasEvaluator:
    """Wrapper around RAGAS evaluation tailored for interactive queries."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._llm = LangchainLLMWrapper(langchain_llm=OllamaLLM(model=model_name, temperature=0))
        self._embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        self._ragas_embeddings = RagasLangchainEmbeddings(embeddings=self._embedding_model)
        self._metrics = [faithfulness, answer_relevancy, context_precision]

    def evaluate(self, question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
        if not answer:
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "combined": 0.0,
            }

        dataset = Dataset.from_dict(
            {
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
                "ground_truths": [[answer if answer else ""]],
            }
        )

        try:
            result = evaluate(
                dataset=dataset,
                metrics=self._metrics,
                llm=self._llm,
                embeddings=self._ragas_embeddings,
            )
            scores = result.to_pandas().iloc[0].to_dict()
        except Exception as exc:  # noqa: BLE001
            print(f"RAGAS evaluation error: {str(exc)}")  # Debug output
            import traceback
            traceback.print_exc()  # Print full traceback
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "combined": 0.0,
                "error": str(exc),
            }

        faith = float(scores.get("faithfulness", 0.0))
        relevancy = float(scores.get("answer_relevancy", 0.0))
        precision = float(scores.get("context_precision", 0.0))
        combined = (faith + relevancy + precision) / 3.0
        return {
            "faithfulness": faith,
            "answer_relevancy": relevancy,
            "context_precision": precision,
            "combined": combined,
        }
