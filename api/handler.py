"""AWS Lambda adapter for the FastAPI portfolio assistant."""
from mangum import Mangum

from api.main import app

handler = Mangum(app, lifespan="off")
