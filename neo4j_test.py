import asyncio
import sys
from pathlib import Path

# 添加 graphiti 目录到路径中
sys.path.insert(0, str(Path(__file__).parent / "graphiti"))

from graphiti_core.driver.neo4j_driver import Neo4jDriver

# --- 配置部分 ---
# 远程数据库地址 (如果是 Neo4j Aura 云服务，通常是 neo4j+s://...)
# 如果是自己搭建的服务器，通常是 bolt://IP地址:7687
URI = "neo4j://10.7.236.197:7999"

USER = "neo4j"
PASSWORD = "12345678"

async def create_student_and_school(driver: Neo4jDriver, student_name: str, school_name: str):
    """
    使用 Neo4jDriver 执行 Cypher 语句。
    使用 $参数名 的方式传参可以防止注入攻击，并提高性能。
    """
    query = """
    MERGE (s:Student {name: $student_name})
    MERGE (u:University {name: $school_name})
    MERGE (s)-[:STUDIES_AT]->(u)
    RETURN s, u
    """
    
    result = await driver.execute_query(
        query, 
        params={'student_name': student_name, 'school_name': school_name}
    )
    
    # 打印结果以确认
    if result.records:
        record = result.records[0]
        print(f"成功创建/匹配: {record['s']['name']} -> {record['u']['name']}")

async def main():
    # 1. 创建驱动实例
    driver = Neo4jDriver(
        uri=URI,
        user=USER,
        password=PASSWORD,
        database='neo4j'
    )
    
    try:
        
        # 2. 执行写入操作
        await create_student_and_school(driver, "Cindy", "UCSD")
        await create_student_and_school(driver, "Grace", "UCLA")
        
        print("连接成功！")
    except Exception as e:
        print(f"连接或执行出错: {e}")
    finally:
        # 3. 关闭驱动连接
        await driver.close()

if __name__ == "__main__":
    asyncio.run(main())
