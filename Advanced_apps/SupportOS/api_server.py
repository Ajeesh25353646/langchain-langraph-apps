"""Production ASGI entry point; imports the existing graph exactly once."""

from logger import save_ticket_log
from main import app as support_graph

from support_api.app import create_app

app = create_app(support_graph, save_ticket_log)
