import os
import sys
import argparse
from config import Config
from knowledge_base import KnowledgeBase
from llm_engine import LLMEngine
from agents import PlannerAgent, RetrievalAgent, AnswerAgent, CriticAgent, RevisionAgent
from utils import TextUtils

def main():
    parser = argparse.ArgumentParser(description="Multi-Agent RAG System for Climate Policy Analysis")
    parser.add_argument("--pdf", type=str, help="Path to the climate policy PDF file")
    parser.add_argument("--query", type=str, help="Single query to run (non-interactive mode)")
    args = parser.parse_args()

    # 1. Initialize Components
    print("\n=== Initializing Multi-Agent RAG System ===")
    
    # Locate PDF
    pdf_path = args.pdf
    if not pdf_path:
        # Auto-detect PDF in current directory
        pdfs = [f for f in os.listdir('.') if f.endswith('.pdf')]
        if pdfs:
            pdf_path = pdfs[0]
            print(f"Auto-detected PDF: {pdf_path}")
        else:
            print("Error: No PDF file provided or found in the current directory.")
            print("Usage: python main.py --pdf <path_to_pdf>")
            return

    # Initialize KB
    kb = KnowledgeBase()
    try:
        kb.load_pdf(pdf_path)
    except Exception as e:
        print(f"Failed to load PDF: {e}")
        return

    # Initialize LLM
    llm = LLMEngine()
    
    # Initialize Agents
    planner = PlannerAgent()
    retriever = RetrievalAgent(kb)
    answerer = AnswerAgent(llm)
    critic = CriticAgent()
    reviser = RevisionAgent(llm)
    
    print("\nSystem Ready! Type 'exit' to quit.\n")

    # 2. Query Loop
    if args.query:
        query_list = [args.query]
    else:
        query_list = None

    while True:
        if query_list is not None:
            if not query_list:
                break
            query = query_list.pop(0)
        else:
            query = input("\nUser Query: ").strip()
            if query.lower() in ['exit', 'quit']:
                break
        
        if not query:
            continue

        print("-" * 50)
        print(f"Processing Query: {query}")
        
        # --- Step 1: Planning ---
        plan = planner.analyze_query(query)
        print(f"\nDetected Complexity: {'High' if plan['is_complex'] else 'Low'} (Score: {plan['complexity_score']})")
        print(f"Subtasks: {plan['subtasks']}")
        
        final_answer = ""
        
        for i, subtask in enumerate(plan['subtasks']):
            print(f"\n--- Executing Subtask {i+1}: {subtask} ---")
            
            # --- Step 2: Retrieval ---
            retrieval_result = retriever.retrieve(subtask)
            context = retrieval_result['params']
            
            print(f"Retrieved Sources: {len(context)} chunks")
            for idx, c in enumerate(context):
                print(f"  [{idx+1}] Score: {c['score']:.4f} (Page {c['metadata']['page']}) - Section: {c['metadata']['section']}")
            
            if not context:
                print("No relevant information found.")
                final_answer += f"\nSubtask {i+1}: No information found."
                continue

            # --- Step 3: Answer Generation ---
            answer = answerer.generate_answer(subtask, context)
            print(f"\nInitial Answer: {answer}")
            
            # --- Step 4: Critique ---
            critique = critic.evaluate(subtask, answer, context)
            print(f"Critic Score: {critique['score']}/10")
            if critique['critique']:
                print(f"Critique Reasons: {', '.join(critique['critique'])}")
            
            # --- Step 5: Revision (if needed) ---
            current_answer = answer
            loop_count = 0
            while critique['score'] < 7 and loop_count < Config.MAX_REVISION_LOOPS:
                print(f"\n... Revising Attempt {loop_count+1} ...")
                current_answer = reviser.revise(subtask, current_answer, critique['critique'], context)
                print(f"Revised Answer: {current_answer}")
                
                # Re-evaluate
                critique = critic.evaluate(subtask, current_answer, context)
                print(f"New Critic Score: {critique['score']}/10")
                loop_count += 1
            
            final_answer += f"\n{current_answer}" # Accumulate answers if multiple subtasks

        print("\n" + "="*50)
        print("FINAL OUTPUT")
        print("="*50)
        print(final_answer.strip())
        print("="*50)

if __name__ == "__main__":
    main()
