# schemas.py

from pydantic import BaseModel

class ChurnInput(BaseModel):
    """
    Input features for a single churn prediction.
    """
    tenure: int
    MonthlyCharges: float
    TotalCharges: float

    # This allows you to provide an example in the API docs
    class Config:
        json_schema_extra = {
            "example": {
                "tenure": 12,
                "MonthlyCharges": 79.85,
                "TotalCharges": 990.5
            }
        }