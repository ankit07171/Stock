from fastapi import APIRouter, HTTPException

from services.analysis import (
    get_price_history,
    get_basic_info,
    calculate_technical_indicators
)

router = APIRouter(prefix="/stock", tags=["Stock Analysis"])


@router.get("/info/{symbol}")
def stock_info(symbol: str):
    try:
        return get_basic_info(symbol)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/history/{symbol}")
def price_history(symbol: str, period: str = "1mo", interval: str = "1d"):
    try:
        return get_price_history(symbol, period, interval)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/indicators/{symbol}")
def indicators(symbol: str, period: str = "6mo"):
    try:
        return calculate_technical_indicators(symbol, period)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
