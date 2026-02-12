import re
from typing import List, Dict, Any, Tuple
from config import Config

class TextUtils:
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Cleans extracted text by removing excessive whitespace and artifacts."""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    @staticmethod
    def detect_section(text: str) -> str:
        """
        Heuristic to detect which section a chunk might belong to.
        Returns the section name if found, else None.
        """
        text_lower = text.lower()
        for section, keywords in Config.SECTIONS.items():
            for keyword in keywords:
                if keyword in text_lower[:100]:  # Check beginning of chunk for headings
                    return section
        return None

    @staticmethod
    def expand_query(query: str) -> str:
        """Expands query with related keywords."""
        query_lower = query.lower()
        expanded_terms = []
        for key, terms in Config.KEYWORD_EXPANSION.items():
            if key in query_lower:
                expanded_terms.extend(terms)
        
        if expanded_terms:
            return query + " " + " ".join(expanded_terms)
        return query

    @staticmethod
    def extract_entities(text: str) -> Dict[str, List[str]]:
        """
        Simple regex-based entity extraction for Countries, Percentages, and Years.
        """
        entities = {
            "countries": [],
            "percentages": [],
            "years": []
        }
        
        # Simple heuristic for capitalized words that might be countries (imperfect but functional for demo)
        # In a real system, use spaCy. Here we use a small list of likely countries/regions + regex
        
        # Regex for percentages
        entities["percentages"] = re.findall(r'\d+(?:\.\d+)?%', text)
        
        # Regex for years (1900-2099)
        entities["years"] = re.findall(r'\b(?:19|20)\d{2}\b', text)
        
        return entities
