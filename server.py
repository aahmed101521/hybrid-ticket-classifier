from fastapi import FastAPI
from pydantic import BaseModel

# We import the "silent traffic cop" you built in Step 7!
from batch_processor import get_category 

# Initialize the web application
app = FastAPI(title="Hybrid AI Ticket Classifier")

# Define the format we expect data to arrive in
class TicketRequest(BaseModel):
    log_message: str

# Create our API Endpoint
@app.post("/classify")
def classify_ticket(ticket: TicketRequest):
    """
    Receives a single ticket over the web, routes it through our 
    Hybrid AI (Regex -> BERT -> LLM), and returns the category.
    """
    # Run the AI logic
    predicted_category = get_category(ticket.log_message)
    
    # Return the result as a clean JSON response
    return {
        "original_message": ticket.log_message,
        "assigned_category": predicted_category
    }

# A simple health check to make sure the server is awake
@app.get("/")
def read_root():
    return {"status": "AI Server is Online and Ready!"}