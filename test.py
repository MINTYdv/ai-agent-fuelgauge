import os,clickhouse_connect as c;
from dotenv import load_dotenv as l;l();
print(c.get_client(host=os.environ['CLICKHOUSE_HOST'].replace('https://','').split(':')[0],username=os.environ['CLICKHOUSE_USER'],password=os.environ['CLICKHOUSE_PASSWORD'],secure=True).command('SELECT 1'))