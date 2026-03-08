"""Project 3.1: Synthetic Test Set Generation using Ragas TestsetGenerator.

This module generates synthetic test questions and ground truth answers
from the clinical documents for evaluation purposes.
"""

from pathlib import Path
from typing import List, Optional

import pandas as pd
from datasets import Dataset
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.testset import TestsetGenerator

from ..config import OPENAI_API_KEY, RAGAS_EMBEDDINGS, RAGAS_LLM


class TestSetGenerator:
    """Generator for synthetic test sets using Ragas TestsetGenerator.
    
    Creates test questions and ground truth answers from clinical documents
    to evaluate RAG system performance.
    """
    
    def __init__(
        self,
        generator_llm: str = RAGAS_LLM,
        critic_llm: str = RAGAS_LLM,
        embeddings_model: str = RAGAS_EMBEDDINGS,
    ):
        """Initialize the test set generator.
        
        Args:
            generator_llm: LLM model name for generating test questions
            critic_llm: LLM model name for evaluating test quality
            embeddings_model: Embeddings model name for semantic evaluation
        """
        # Read API key from config at runtime (allows updates after dotenv load)
        from ..config import OPENAI_API_KEY as config_api_key
        import os
        api_key = config_api_key or os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required. Please set it in your .env file or environment."
            )
        
        # Create LangChain LLM and Embeddings objects
        generator_llm_obj = ChatOpenAI(
            model=generator_llm,
            api_key=api_key,
            temperature=0.7,
        )
        critic_llm_obj = ChatOpenAI(
            model=critic_llm,
            api_key=api_key,
            temperature=0.7,
        )
        embeddings_obj = OpenAIEmbeddings(
            model=embeddings_model,
            openai_api_key=api_key,
        )
        
        # Initialize TestsetGenerator with LangChain objects
        self.testset_generator = TestsetGenerator.from_langchain(
            generator_llm=generator_llm_obj,
            critic_llm=critic_llm_obj,
            embeddings=embeddings_obj,
        )
    
    def generate_testset(
        self,
        documents: List[Document],
        test_size: int = 20,
        distribution: Optional[dict] = None,
    ) -> Dataset:
        """Generate synthetic test set from documents.
        
        Args:
            documents: List of Document objects to generate tests from
            test_size: Number of test examples to generate
            distribution: Distribution of question types (optional)
            
        Returns:
            HuggingFace Dataset with test questions and ground truth
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        # Generate test set
        # Note: Ragas handles default distributions internally, so we pass None
        # If custom distribution is needed, it should be a Distributions object, not a dict
        testset = self.testset_generator.generate_with_langchain_docs(
            documents=documents,
            test_size=test_size,
            distributions=None,  # Use default distribution
        )
        
        return testset
    
    def save_testset(self, testset: Dataset, output_path: Path) -> None:
        """Save test set to CSV file.
        
        Args:
            testset: HuggingFace Dataset to save
            output_path: Path to save CSV file
        """
        # Convert to pandas DataFrame
        df = testset.to_pandas()
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
    
    def load_testset(self, input_path: Path) -> Dataset:
        """Load test set from CSV file.
        
        Args:
            input_path: Path to CSV file
            
        Returns:
            HuggingFace Dataset
        """
        if not input_path.exists():
            raise FileNotFoundError(f"Test set file not found: {input_path}")
        
        df = pd.read_csv(input_path)
        return Dataset.from_pandas(df)


if __name__ == "__main__":
    """Generate synthetic test set from documents."""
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
    from src.ingestion import ClinicalPDFParser, SemanticChunker
    
    print("=" * 60)
    print("Step 4: Generate Synthetic Test Set")
    print("=" * 60)
    
    try:
        # Load or create chunked documents
        chunks_file = Path(__file__).parent.parent.parent / "data" / "chunks.pkl"
        
        if chunks_file.exists():
            print("\n[1/3] Loading chunked documents...")
            with open(chunks_file, "rb") as f:
                all_documents = pickle.load(f)
            print(f"  ✓ Loaded {len(all_documents)} chunks")
        else:
            print("\n[1/3] Parsing and chunking PDFs...")
            raw_docs = ClinicalPDFParser.parse_directory(RAW_PDFS_DIR)
            chunker = SemanticChunker()
            all_documents = chunker.chunk_documents(raw_docs)
            print(f"  ✓ Created {len(all_documents)} chunks")
        
        # Use all documents for question generation (one-time full processing)
        # Note: This will embed all chunks which may take longer and use more API quota
        # For cost-saving, you can uncomment the sampling code below to limit to 400 chunks
        documents = all_documents
        
        # OPTIONAL: Uncomment below to sample a subset for cost savings
        # import random
        # MAX_CHUNKS_FOR_GENERATION = 400  # Process chunks in batches of 400
        # if len(all_documents) > MAX_CHUNKS_FOR_GENERATION:
        #     print(f"\n  ⚠️  Sampling {MAX_CHUNKS_FOR_GENERATION} chunks from {len(all_documents)} total")
        #     print(f"     (This reduces API costs while maintaining test quality)")
        #     random.seed(42)  # Reproducible sampling
        #     documents = random.sample(all_documents, MAX_CHUNKS_FOR_GENERATION)
        # else:
        #     documents = all_documents
        
        # Check if test set already exists (avoid expensive regeneration)
        # NOTE: To regenerate test set for optimized system, delete test_set.csv and run again
        testset_path = EVALUATION_RESULTS_DIR / "test_set.csv"
        was_existing = testset_path.exists()
        
        if was_existing:
            print(f"\n[2/3] Test set already exists at {testset_path}")
            print("      Loading existing test set (skipping generation to save API costs)...")
            print("      NOTE: To regenerate with optimized settings, delete test_set.csv first")
            test_gen = TestSetGenerator()
            testset = test_gen.load_testset(testset_path)
            # Loaded testset is a Dataset, can use len() directly
            num_existing = len(testset)
            print(f"  ✓ Loaded existing test set with {num_existing} questions")
        else:
            # Generate test set
            print(f"\n[2/3] Generating test questions from {len(documents)} chunks...")
            print(f"      (Using ALL {len(documents)} chunks - may take 5-15 minutes and use API quota)")
            test_gen = TestSetGenerator()
            testset = test_gen.generate_testset(documents, test_size=10)
            
            # Save test set
            print("\n[3/3] Saving test set...")
            test_gen.save_testset(testset, testset_path)
        
        print(f"\n✓ Test set ready!")
        # Get count from the dataset (TestDataset objects don't support subscripting, convert to pandas)
        try:
            # Try to convert to pandas to get count
            df = testset.to_pandas()
            num_questions = len(df)
        except (AttributeError, TypeError):
            # Fallback: if testset was just saved, read from file
            try:
                import pandas as pd
                df = pd.read_csv(testset_path)
                num_questions = len(df)
            except:
                num_questions = "N/A"
        print(f"  ✓ Test questions: {num_questions}")
        if was_existing:
            print(f"  ✓ Using existing test set: {testset_path}")
            print(f"     (To regenerate, delete this file and run again)")
        else:
            print(f"  ✓ Saved to: {testset_path}")
        print(f"\nReady for evaluation. Run: python -m src.evaluation.metrics")
        
    except Exception as e:
        error_msg = str(e)
        error_type = type(e).__name__
        
        # Check for connection errors
        if "connection" in error_msg.lower() or "ConnectError" in error_type or "name resolution" in error_msg.lower():
            print(f"\n✗ Error: Network connection failed")
            print("\n  The system cannot connect to OpenAI API. Possible causes:")
            print("\n  1. Internet connection issue:")
            print("     - Check your internet connection")
            print("     - Try: ping api.openai.com")
            print("\n  2. WSL2 networking issue (if using WSL2):")
            print("     - Restart WSL2: wsl --shutdown (from Windows), then restart")
            print("     - Check DNS resolution: nslookup api.openai.com")
            print("\n  3. Firewall/Proxy blocking:")
            print("     - Check if a firewall is blocking OpenAI API")
            print("     - If behind a proxy, configure proxy settings")
            print("\n  4. DNS resolution issue:")
            print("     - Try: sudo systemctl restart systemd-resolved (Linux)")
            print("     - Or use a different DNS (e.g., 8.8.8.8)")
            print("\n  5. VPN interference:")
            print("     - Try disabling VPN if active")
        # Check for API quota errors
        elif "quota" in error_msg.lower() or "429" in error_msg or "insufficient_quota" in error_msg.lower():
            print(f"\n✗ Error: OpenAI API quota exceeded")
            print("\n  Possible solutions:")
            print("  1. Check your OpenAI account usage: https://platform.openai.com/usage")
            print("  2. Add credits or upgrade your plan: https://platform.openai.com/account/billing")
            print("  3. Wait for quota reset (if applicable)")
            print("  4. Use a different API key with available quota")
        else:
            print(f"\n✗ Error ({error_type}): {e}")
            import traceback
            traceback.print_exc()
        exit(1)
