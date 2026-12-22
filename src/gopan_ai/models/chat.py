from typing import Any

from pydantic import BaseModel


class ChatReq(BaseModel):
    session_id:str
    uid:str
    message:str
class ChatResponse(BaseModel):
    type:str
    data:Any=None