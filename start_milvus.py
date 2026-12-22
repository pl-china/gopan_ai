from milvus import default_server
from pymilvus import connections, utility

# 1. 启动内置的 Milvus Lite 服务
# 注意：start() 是阻塞操作，如果需要在同一脚本中继续执行其他代码，
# 建议使用上下文管理器（with语句）或在单独线程/进程中运行
default_server.start()

try:
    # 2. 连接到本地启动的服务
    # default_server.listen_port 会自动获取分配的端口号
    connections.connect(host="127.0.0.1", port=default_server.listen_port)

    # 3. 验证连接是否成功
    version = utility.get_server_version()
    print(f"Milvus Lite 启动成功，版本号: {version}")

    # 在此处执行你的向量数据库操作...

finally:
    # 4. 停止服务（程序退出时调用）
    default_server.stop()
