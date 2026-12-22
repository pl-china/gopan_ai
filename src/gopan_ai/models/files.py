from pydantic import BaseModel


class FileReq(BaseModel):
    content_id: str
    file_path: str
    uid: str
    file_type: str
