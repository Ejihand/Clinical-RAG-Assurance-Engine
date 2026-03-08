"""Project 3.2: Metric Suite using Ragas for evaluation.

This module runs Ragas evaluation on the RAG system, scoring it on
Faithfulness, Answer Relevancy, and Context Precision, then exports results to CSV.
"""

from pathlib import Path
from typing import Callable, Dict, Optional

import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    faithfulness,
)

from ..config import EVALUATION_RESULTS_DIR, OPENAI_API_KEY, RAGAS_EMBEDDINGS, RAGAS_LLM


class EvaluationMetrics:
    """Evaluation suite using Ragas metrics for RAG system assessment.
    
    Evaluates the system on:
    - Faithfulness: How grounded the answer is in the context
    - Answer Relevancy: How relevant the answer is to the question
    - Context Precision: Precision of retrieved context
    """
    
    def __init__(
        self,
        embeddings_model: str = RAGAS_EMBEDDINGS,
        llm_model: str = RAGAS_LLM,
    ):
        """Initialize the evaluation metrics.
        
        Args:
            embeddings_model: Embeddings model name for semantic metrics
            llm_model: LLM model name for evaluation
        """
        # Read API key from config at runtime (allows updates after dotenv load)
        from ..config import OPENAI_API_KEY as config_api_key
        import os
        api_key = config_api_key or os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required. Please set it in your .env file or environment."
            )
        
        # Create LangChain LLM and Embeddings objects (Ragas requires objects, not strings)
        self.llm = ChatOpenAI(
            model=llm_model,
            api_key=api_key,
            temperature=0.0,  # Deterministic for evaluation
        )
        self.embeddings = OpenAIEmbeddings(
            model=embeddings_model,
            openai_api_key=api_key,
        )
        
        # Define metrics
        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
        ]
    
    def evaluate_rag_system(
        self,
        testset: Dataset,
        rag_chain: Callable,
        batch_size: int = 10,
    ) -> Dataset:
        """Evaluate RAG system on test set.
        
        Args:
            testset: Dataset with test questions and ground truth
            rag_chain: RAG chain function that takes a question and returns answer + contexts
            batch_size: Batch size for evaluation
            
        Returns:
            Dataset with evaluation results
        """
        # Prepare evaluation dataset
        # Ragas expects: question, answer, contexts, ground_truth
        eval_dataset = self._prepare_eval_dataset(testset, rag_chain)
        
        # Run evaluation (Ragas requires LangChain objects, not strings)
        results = evaluate(
            dataset=eval_dataset,
            metrics=self.metrics,
            llm=self.llm,
            embeddings=self.embeddings,
        )
        
        return results
    
    def _prepare_eval_dataset(
        self, testset: Dataset, rag_chain: Callable
    ) -> Dataset:
        """Prepare dataset for Ragas evaluation.
        
        Args:
            testset: Test dataset with questions
            rag_chain: RAG chain function
            
        Returns:
            Dataset formatted for Ragas evaluation
        """
        questions = testset["question"]
        # Check if ground_truth column exists in the dataset
        if "ground_truth" in testset.column_names:
            ground_truths = testset["ground_truth"]
        else:
            ground_truths = [None] * len(questions)
        
        answers = []
        contexts_list = []
        
        for question in questions:
            # Get answer and contexts from RAG chain
            result = rag_chain(question)
            
            if isinstance(result, dict):
                answer = result.get("answer", "")
                contexts = result.get("contexts", result.get("source_documents", []))
            elif isinstance(result, tuple):
                answer, contexts = result
            else:
                answer = str(result)
                contexts = []
            
            # Convert contexts to list of strings if needed
            if contexts and isinstance(contexts[0], dict):
                contexts = [ctx.get("page_content", str(ctx)) for ctx in contexts]
            elif not isinstance(contexts, list):
                contexts = [str(contexts)]
            
            answers.append(answer)
            contexts_list.append(contexts)
        
        # Create evaluation dataset
        eval_data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts_list,
            "ground_truth": ground_truths,
        }
        
        return Dataset.from_dict(eval_data)
    
    def save_results(
        self,
        results: Dataset,
        output_path: Optional[Path] = None,
        filename: str = "evaluation_results.csv",
    ) -> Path:
        """Save evaluation results to CSV.
        
        Args:
            results: Ragas evaluation results Dataset
            output_path: Optional custom output path
            filename: Output filename (used if output_path not provided)
            
        Returns:
            Path to saved CSV file
        """
        if output_path is None:
            output_path = EVALUATION_RESULTS_DIR / filename
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to pandas DataFrame
        df = results.to_pandas()
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        
        return output_path
    
    def compute_aggregate_metrics(self, results: Dataset) -> Dict[str, float]:
        """Compute aggregate metrics from evaluation results.
        
        Args:
            results: Ragas evaluation results Dataset
            
        Returns:
            Dictionary with average metric scores
        """
        df = results.to_pandas()
        
        aggregate_metrics = {
            "faithfulness": df["faithfulness"].mean() if "faithfulness" in df.columns else None,
            "answer_relevancy": df["answer_relevancy"].mean() if "answer_relevancy" in df.columns else None,
            "context_precision": df["context_precision"].mean() if "context_precision" in df.columns else None,
        }
        
        # Remove None values
        aggregate_metrics = {k: v for k, v in aggregate_metrics.items() if v is not None}
        
        return aggregate_metrics
    
    def print_summary(self, results: Dataset) -> None:
        """Print summary of evaluation results.
        
        Args:
            results: Ragas evaluation results Dataset
        """
        metrics = self.compute_aggregate_metrics(results)
        
        print("\n" + "=" * 60)
        print("RAG System Evaluation Results")
        print("=" * 60)
        
        for metric_name, score in metrics.items():
            if score is not None:
                print(f"{metric_name.capitalize()}: {score:.4f}")
        
        print("=" * 60 + "\n")


if __name__ == "__main__":
    """Run clinical evaluation on the RAG system."""
    import os
    import sys
    import pickle
    from pathlib import Path
    from dotenv import load_dotenv
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Update config.OPENAI_API_KEY after loading .env (config may be imported by dependencies)
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    import src.config
    src.config.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    from src.config import RAW_PDFS_DIR, EVALUATION_RESULTS_DIR
    from src.ingestion import ClinicalPDFParser, SemanticChunker, VectorStoreManager
    from src.rag import HybridRetriever, ClinicalRAGGenerator
    from src.evaluation.generator import TestSetGenerator
    
    print("=" * 60)
    print("Step 5: Run Clinical Evaluation")
    print("=" * 60)
    
    try:
        # Load test set
        testset_path = EVALUATION_RESULTS_DIR / "test_set.csv"
        if not testset_path.exists():
            print(f"\n✗ Error: Test set not found at {testset_path}")
            print("  Please run: python -m src.evaluation.generator first")
            exit(1)
        
        print("\n[1/4] Loading test set...")
        test_gen = TestSetGenerator()
        testset = test_gen.load_testset(testset_path)
        print(f"  ✓ Loaded {len(testset)} test questions")
        
        # Setup RAG system
        print("\n[2/4] Setting up RAG system...")
        vs_manager = VectorStoreManager()
        vector_store = vs_manager.get_vector_store()
        
        # Load chunked documents for BM25
        chunks_file = Path(__file__).parent.parent.parent / "data" / "chunks.pkl"
        if chunks_file.exists():
            with open(chunks_file, "rb") as f:
                chunked_docs = pickle.load(f)
        else:
            # Parse and chunk if cache doesn't exist
            raw_docs = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
            chunker = SemanticChunker()
            chunked_docs = chunker.chunk_documents(raw_docs)
        
        retriever = HybridRetriever(vector_store, chunked_docs)
        generator = ClinicalRAGGenerator(retriever)
        print(f"  ✓ RAG system ready")
        
        # Create RAG chain function
        print("\n[3/4] Running evaluation (this may take several minutes)...")
        def rag_chain(question):
            result = generator.generate(question, return_source_documents=True)
            contexts = [doc.page_content for doc in result['source_documents']]
            return {'answer': result['answer'], 'contexts': contexts}
        
        metrics = EvaluationMetrics()
        results = metrics.evaluate_rag_system(testset, rag_chain)
        
        # Save results
        print("\n[4/4] Saving evaluation results...")
        results_path = metrics.save_results(results, EVALUATION_RESULTS_DIR / "evaluation_results.csv")
        
        # Print summary
        metrics.print_summary(results)
        print(f"✓ Results saved to: {results_path}")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
