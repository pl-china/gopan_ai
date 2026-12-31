import numpy
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from pysbd.utils import TextSpan


class FileReq(BaseModel):
    content_id: str
    file_path: str
    uid: str
    file_type: str


class DocumentChunk(BaseModel):
    """gopan_collection 中的一条文档切片。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str  # 主键，由文件 ID、用户 ID 和切片序号拼成
    text: str
    uid: str  # 用户 ID，也是集合分区键
    compressed_spans:list[TextSpan]

