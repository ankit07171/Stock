from fastapi import FastAPI
from routers.stocks import router as stock_router

app = FastAPI(title="Stock Analysis API", version="1.0")

app.include_router(stock_router)

@app.get("/")
def home():
    return {"status": "Stock Analysis API Running"}
