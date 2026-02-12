import os

class Config:
    # Model Configurations
    EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
    LLM_MODEL_NAME = 'google/flan-t5-base'  # A good balance for CPU execution
    
    # Retrieval Configurations
    CHUNK_SIZE = 700
    CHUNK_OVERLAP = 100
    TOP_K_RETRIEVAL = 3
    SIMILARITY_THRESHOLD = 0.3  # Cosine similarity threshold for low confidence
    
    # Loop Limits
    MAX_REVISION_LOOPS = 2
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    
    # Section Keywords for Boosting
    SECTIONS = {
        "objectives": ["objective", "goal", "aim", "purpose"],
        "targets": ["target", "commitment", "pledge", "reduction"],
        "implementation": ["strategy", "plan", "roadmap", "implementation"],
        "challenges": ["challenge", "barrier", "limitation", "obstacle", "risk"]
    }

    # Keyword Expansion Dictionary
    KEYWORD_EXPANSION = {
        "emission targets": ["carbon reduction targets", "net zero goals", "CO2 reduction", "ghg emissions"],
        "mitigation": ["reduction strategies", "abatement", "decarbonization"],
        "adaptation": ["resilience", "adjustment", "preparedness"],
        "stakeholders": ["partners", "groups", "organizations", "communities"]
    }
