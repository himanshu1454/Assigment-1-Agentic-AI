from typing import List, Dict, Any
from config import Config
from utils import TextUtils
from knowledge_base import KnowledgeBase
from llm_engine import LLMEngine

class Agent:
    def __init__(self, name: str):
        self.name = name

class PlannerAgent(Agent):
    def __init__(self):
        super().__init__("Planner")

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Determines if a query is complex and needs decomposition.
        
        Complexity heuristics:
        1. Contains "compare", "difference", "vs"
        2. Contains "and" joining two distinct concepts
        3. Length > 10 words
        """
        complexity_score = 0
        is_complex = False
        subtasks = []

        query_lower = query.lower()
        if any(w in query_lower for w in ["compare", "difference", "versus", "vs "]):
            complexity_score += 2
        
        if " and " in query_lower and len(query.split()) > 8:
            complexity_score += 1
            
        if complexity_score >= 1:
            is_complex = True
            # Simple heuristic splitting
            if "compare" in query_lower:
                # E.g., "Compare X and Y" -> "Retrieve info about X", "Retrieve info about Y", "Compare them"
                # This is a bit hard to do generically without an LLM planner, but we can try basic splitting
                parts = query.split(" and ")
                if len(parts) == 2:
                    subtasks = [
                        f"Find information about {parts[0].replace('compare', '').strip()}",
                        f"Find information about {parts[1].strip()}",
                        "Synthesize comparison"
                    ]
                else:
                    subtasks = [query] # Fallback
            else:
                 subtasks = [query]
        else:
            subtasks = [query]
            
        return {
            "is_complex": is_complex,
            "subtasks": subtasks,
            "complexity_score": complexity_score
        }

class RetrievalAgent(Agent):
    def __init__(self, kb: KnowledgeBase):
        super().__init__("Retrieval")
        self.kb = kb

    def retrieve(self, query: str) -> Dict[str, Any]:
        print(f"[{self.name}] Retrieving for: {query}")
        results = self.kb.search(query)
        
        # Check low confidence
        if not results or results[0]['score'] < Config.SIMILARITY_THRESHOLD:
            print(f"[{self.name}] Low confidence retrieval detected.")
            return {"params": [], "confidence": "low"}
            
        return {"params": results, "confidence": "high"}

class AnswerAgent(Agent):
    def __init__(self, llm: LLMEngine):
        super().__init__("Answer")
        self.llm = llm

    def generate_answer(self, query: str, context: List[Dict]) -> str:
        print(f"[{self.name}] Generating answer...")
        
        # Construct Prompt
        context_str = "\n\n".join([f"Source (Page {c['metadata']['page']}): {c['text']}" for c in context])
        
        prompt = f"""
        Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        
        Context:
        {context_str}
        
        Question: {query}
        
        Helpful Answer:
        """
        
        # Truncate to fit model limits (heuristic)
        if len(prompt) > 2000:
            prompt = prompt[:2000] + "... (truncated)"
            
        response = self.llm.generate_answer(prompt)
        return response.strip()

class CriticAgent(Agent):
    def __init__(self):
        super().__init__("Critic")

    def evaluate(self, query: str, answer: str, context: List[Dict]) -> Dict[str, Any]:
        """
        Evaluates the answer based on:
        1. Relevance (does it answer the query?)
        2. Grounding (is it supported by context?)
        """
        print(f"[{self.name}] Evaluating answer...")
        
        score = 10
        critique = []
        
        # 1. Check for "I don't know"
        if "I don't know" in answer or "don't have enough information" in answer:
            score = 0
            critique.append("Model admitted lack of knowledge.")
            return {"score": score, "critique": critique}

        # 2. Heuristic: Check intersection of answer words with context words
        # This is a proxy for "hallucination check" without another LLM
        answer_words = set(TextUtils.clean_text(answer).lower().split())
        context_text = " ".join([c['text'] for c in context]).lower()
        
        # Filter stopwords
        stopwords = {"the", "a", "an", "is", "of", "to", "in", "and", "for"}
        keywords = answer_words - stopwords
        
        if not keywords:
             score = 5
             critique.append("Answer is generic or empty.")
        else:
            overlap = 0
            for word in keywords:
                if word in context_text:
                    overlap += 1
            
            overlap_ratio = overlap / len(keywords)
            
            if overlap_ratio < 0.5:
                score -= 4
                critique.append("Low grounding: Answer contains many words not found in context.")
        
        if len(answer) < 20:
            score -= 2
            critique.append("Answer is too short.")

        return {
            "score": score,
            "critique": critique
        }

class RevisionAgent(Agent):
    def __init__(self, llm: LLMEngine):
        super().__init__("Revision")
        self.llm = llm

    def revise(self, query: str, answer: str, critique: List[str], context: List[Dict]) -> str:
        print(f"[{self.name}] Revising answer...")
        
        context_str = "\n".join([c['text'] for c in context])
        critique_str = "\n".join(critique)
        
        prompt = f"""
        Original Question: {query}
        Original Answer: {answer}
        Critique: {critique_str}
        
        Context:
        {context_str}
        
        Task: Rewrite the answer to address the critique and better answer the question using the context.
        
        Revised Answer:
        """
         # Truncate
        if len(prompt) > 2000:
             prompt = prompt[:2000]
             
        response = self.llm.generate_answer(prompt)
        return response.strip()
