"""Project 2.2: Context-Aware Generator with Strict Clinical Prompt.

This module implements the RAG chain with a strict system prompt that
ensures responses are grounded in the provided context only.
"""

from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..config import LLM_MODEL, LLM_TEMPERATURE, OPENAI_API_KEY


# Strict clinical system prompt for faithfulness
CLINICAL_SYSTEM_PROMPT = """You are a clinical assistant specialized in WHO Malaria Guidelines. 
Your role is to provide accurate, evidence-based information ONLY from the provided clinical context.

CRITICAL RULES:
1. Use ONLY information from the provided context documents.
2. If the answer is not in the context, explicitly state: "I cannot find this information in the provided guidelines."
3. Do NOT infer, assume, or provide information beyond what is explicitly stated in the context.
4. For medication dosages, treatments, or procedures, quote the exact information from the context.
5. If asked about topics not covered in the context, clearly indicate the limitation.
6. Maintain clinical precision and accuracy at all times.

Context: {context}

Question: {input}"""


class ClinicalRAGGenerator:
    """RAG generator with strict clinical prompt for maximum faithfulness.
    
    Uses a strict system prompt that enforces context-only responses
    and sets temperature=0 for deterministic, reproducible outputs.
    """
    
    def __init__(
        self,
        retriever,
        model_name: str = LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
    ):
        """Initialize the RAG generator.
        
        Args:
            retriever: Retriever instance (HybridRetriever or compatible)
            model_name: OpenAI model name (default: gpt-4o)
            temperature: Sampling temperature (default: 0.0 for deterministic)
        """
        self.retriever = retriever
        
        # Validate API key
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Please set it in your .env file or environment."
            )
        
        # Initialize LLM with zero temperature for clinical accuracy
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=OPENAI_API_KEY,
        )
        
        # OPTIMIZED prompt template for maximum faithfulness and relevancy
        # Enhanced to achieve >95% faithfulness and answer relevancy metrics
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", """You are a clinical assistant specialized in WHO Malaria Guidelines. 
Your role is to provide accurate, evidence-based information ONLY from the provided clinical context.

CRITICAL RULES FOR MAXIMUM FAITHFULNESS AND RELEVANCY:
1. Use ONLY information from the provided context documents. Do not add any external knowledge.
2. Extract and present information directly from the context. Quote key facts, numbers, and recommendations verbatim when possible.
3. If the answer is not in the context, explicitly state: "I cannot find this information in the provided guidelines."
4. Do NOT infer, assume, extrapolate, or provide information beyond what is explicitly stated in the context.
5. For medication dosages, treatments, procedures, or recommendations, quote the exact information from the context with specific details.
6. Structure your answer to directly address the question using only relevant information from the context.
7. If multiple relevant pieces of information exist in the context, include all relevant details to provide a complete answer.
8. Maintain clinical precision and accuracy at all times. Use the exact terminology from the context.
9. Do not add introductory phrases, disclaimers, or explanations that are not in the context.

Your answer must be:
- Directly grounded in the provided context (faithfulness)
- Directly relevant to the question asked (relevancy)
- Comprehensive yet precise

Context: {context}"""),
                ("human", "{input}"),
            ]
        )
    
    def generate(
        self, query: str, return_source_documents: bool = False
    ) -> dict:
        """Generate a response to a query using RAG.
        
        Args:
            query: User query string
            return_source_documents: If True, include source documents in response
            
        Returns:
            Dictionary with 'answer' and optionally 'source_documents'
        """
        # Retrieve relevant documents
        source_docs = self.retriever.retrieve(query)
        
        # Combine context from retrieved documents
        context = "\n\n".join([doc.page_content for doc in source_docs])
        
        # Format prompt with context and query
        messages = self.prompt.format_messages(context=context, input=query)
        
        # Generate response
        response = self.llm.invoke(messages)
        answer = response.content if hasattr(response, 'content') else str(response)
        
        result = {
            "answer": answer,
        }
        
        if return_source_documents:
            result["source_documents"] = source_docs
        
        return result
    
    def generate_answer(self, query: str) -> str:
        """Generate only the answer text (simplified interface).
        
        Args:
            query: User query string
            
        Returns:
            Answer string
        """
        response = self.generate(query)
        return response["answer"]
    
    def generate_with_context(
        self, query: str
    ) -> tuple[str, List[Document]]:
        """Generate answer with source documents.
        
        Args:
            query: User query string
            
        Returns:
            Tuple of (answer, source_documents)
        """
        response = self.generate(query, return_source_documents=True)
        answer = response["answer"]
        source_docs = response.get("source_documents", [])
        return answer, source_docs

