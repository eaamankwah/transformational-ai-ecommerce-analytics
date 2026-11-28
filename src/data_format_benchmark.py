#!/usr/bin/env python
# coding: utf-8

# # Advanced Data Formats & Python APIs/SDKs
# # Comprehensive Guide to Data Storage and Analysis Tools

"""
This module demonstrates various data formats beyond CSV and Parquet,
along with Python-specific APIs and SDKs for advanced data analysis.

Topics Covered:
1. Data Format Exploration (12+ formats)
2. Python APIs and SDKs
3. Cloud Storage Integration
4. Real-time Data Processing
5. Big Data Technologies
6. Specialized Analytics Tools
"""

import pandas as pd
import numpy as np
import json
import pickle
import sqlite3
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ADVANCED DATA FORMATS & PYTHON APIs/SDKs")
print("Beyond CSV and Parquet")
print("=" * 80)

# Create sample e-commerce data for demonstrations
np.random.seed(42)
n_products = 100

sample_data = pd.DataFrame({
    'product_id': [f'PROD_{i:04d}' for i in range(n_products)],
    'title': [f'Product {i}' for i in range(n_products)],
    'price': np.random.uniform(10, 200, n_products),
    'average_rating': np.random.uniform(4.5, 5.0, n_products),
    'review_count': np.random.randint(10, 1000, n_products),
    'category': np.random.choice(['Electronics', 'Accessories', 'Audio', 'Computing'], n_products),
    'in_stock': np.random.choice([True, False], n_products, p=[0.8, 0.2]),
    'last_updated': pd.date_range('2024-01-01', periods=n_products, freq='D')
})

print(f"\n✅ Created sample dataset with {len(sample_data)} products")
print(f"📊 Columns: {list(sample_data.columns)}")


# # PART 1: DATA FORMAT EXPLORATION

print("\n" + "=" * 80)
print("PART 1: DATA FORMAT EXPLORATION")
print("=" * 80)

# ## Format 1: JSON (JavaScript Object Notation)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 1: JSON - JavaScript Object Notation")
print("=" * 80)

print("\n📝 Overview:")
print("   - Human-readable text format")
print("   - Hierarchical/nested data structures")
print("   - Universal web standard")
print("   - Language-independent")

# Save as JSON
sample_data.to_json('products.json', orient='records', indent=2)
print("\n✅ Saved: products.json (records orientation)")

# Different JSON orientations
sample_data.head(3).to_json('products_split.json', orient='split', indent=2)
sample_data.head(3).to_json('products_index.json', orient='index', indent=2)
sample_data.head(3).to_json('products_columns.json', orient='columns', indent=2)
sample_data.head(3).to_json('products_values.json', orient='values')

print("\n📊 JSON Orientations Available:")
print("   1. 'records' - List of dictionaries (most common)")
print("   2. 'split' - Dict with index, columns, data")
print("   3. 'index' - Dict with index as keys")
print("   4. 'columns' - Dict with columns as keys")
print("   5. 'values' - Just the values array")

# Read JSON back
json_data = pd.read_json('products.json', orient='records')
print(f"\n✅ Read back: {len(json_data)} records")

# Advanced: Nested JSON
nested_product = {
    'product_id': 'PROD_0001',
    'title': 'Premium Headphones',
    'price': 199.99,
    'specifications': {
        'weight': '250g',
        'battery_life': '30 hours',
        'colors': ['Black', 'Silver', 'Blue']
    },
    'reviews': [
        {'user': 'John', 'rating': 5, 'comment': 'Excellent!'},
        {'user': 'Jane', 'rating': 4, 'comment': 'Good quality'}
    ],
    'metadata': {
        'created_at': '2024-01-01',
        'updated_at': '2024-02-01',
        'tags': ['audio', 'wireless', 'premium']
    }
}

with open('nested_product.json', 'w') as f:
    json.dump(nested_product, f, indent=2)

print("\n✅ Created nested JSON with hierarchical structure")

# JSON Lines (JSONL) - one JSON object per line
with open('products.jsonl', 'w') as f:
    for _, row in sample_data.head(5).iterrows():
        f.write(json.dumps(row.to_dict()) + '\n')

print("✅ Created JSONL (JSON Lines) format")

print("\n💡 Use Cases:")
print("   ✓ API responses and requests")
print("   ✓ Configuration files")
print("   ✓ NoSQL databases (MongoDB)")
print("   ✓ Web applications")
print("   ✓ Streaming data (JSONL)")

print("\n⚖️ Pros vs Cons:")
print("   PROS:")
print("   + Human-readable")
print("   + Flexible schema")
print("   + Nested structures")
print("   + Universal support")
print("   CONS:")
print("   - Larger file size")
print("   - Slower parsing")
print("   - No data type enforcement")


# ## Format 2: Pickle (Python-specific binary format)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 2: PICKLE - Python Binary Serialization")
print("=" * 80)

print("\n📝 Overview:")
print("   - Python-native binary format")
print("   - Preserves Python objects exactly")
print("   - Fast serialization/deserialization")
print("   - NOT secure or cross-language")

# Save as pickle
sample_data.to_pickle('products.pkl')
print("\n✅ Saved: products.pkl")

# Can pickle ANY Python object
complex_object = {
    'dataframe': sample_data.head(10),
    'numpy_array': np.random.rand(5, 5),
    'custom_function': lambda x: x ** 2,
    'nested_list': [[1, 2], [3, 4], [5, 6]],
    'set': {1, 2, 3, 4, 5}
}

with open('complex_object.pkl', 'wb') as f:
    pickle.dump(complex_object, f)

print("✅ Pickled complex Python object (dict with mixed types)")

# Read back
loaded_df = pd.read_pickle('products.pkl')
print(f"\n✅ Read back: {len(loaded_df)} records")

with open('complex_object.pkl', 'rb') as f:
    loaded_object = pickle.load(f)
    print(f"✅ Loaded complex object with {len(loaded_object)} keys")

print("\n💡 Use Cases:")
print("   ✓ Machine learning models")
print("   ✓ Cached computations")
print("   ✓ Python-to-Python data transfer")
print("   ✓ Temporary data storage")

print("\n⚖️ Pros vs Cons:")
print("   PROS:")
print("   + Extremely fast")
print("   + Preserves Python types")
print("   + Can store any object")
print("   + Compressed storage")
print("   CONS:")
print("   - Python-only (not cross-language)")
print("   - Security risk (code execution)")
print("   - Version compatibility issues")
print("   - Not human-readable")

print("\n⚠️  SECURITY WARNING:")
print("   Never unpickle data from untrusted sources!")
print("   Pickle can execute arbitrary code during deserialization.")


# ## Format 3: HDF5 (Hierarchical Data Format)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 3: HDF5 - Hierarchical Data Format 5")
print("=" * 80)

print("\n📝 Overview:")
print("   - Designed for large scientific datasets")
print("   - Hierarchical structure (like file system)")
print("   - Efficient compression")
print("   - Partial reading (don't load entire file)")

try:
    # Save as HDF5
    sample_data.to_hdf('products.h5', key='products', mode='w', format='table')
    print("\n✅ Saved: products.h5 (table format)")
    
    # Multiple datasets in one file
    with pd.HDFStore('ecommerce_data.h5', mode='w') as store:
        store['products'] = sample_data
        store['high_rated'] = sample_data[sample_data['average_rating'] >= 4.7]
        store['low_stock'] = sample_data[sample_data['in_stock'] == False]
        store['metadata'] = pd.DataFrame({
            'created': ['2024-01-01'],
            'total_products': [len(sample_data)]
        })
    
    print("✅ Created multi-dataset HDF5 file with 4 tables")
    
    # Read specific dataset
    high_rated = pd.read_hdf('ecommerce_data.h5', key='high_rated')
    print(f"\n✅ Read 'high_rated' table: {len(high_rated)} records")
    
    # Query without loading entire file
    with pd.HDFStore('ecommerce_data.h5', mode='r') as store:
        print(f"\n📚 Available tables: {store.keys()}")
        
        # Query with condition
        expensive = store.select('products', where='price > 100')
        print(f"✅ Queried products with price > 100: {len(expensive)} records")
    
    print("\n💡 Use Cases:")
    print("   ✓ Large scientific datasets")
    print("   ✓ Time-series data")
    print("   ✓ Multi-dimensional arrays")
    print("   ✓ Simulation results")
    print("   ✓ Sensor/IoT data")
    
    print("\n⚖️ Pros vs Cons:")
    print("   PROS:")
    print("   + Very fast I/O")
    print("   + Efficient compression")
    print("   + Partial reading")
    print("   + Multiple datasets per file")
    print("   CONS:")
    print("   - Requires tables library")
    print("   - More complex API")
    print("   - File locking issues")
    print("   - Not as portable as Parquet")

except ImportError:
    print("\n⚠️  HDF5 requires 'tables' package: pip install tables")


# ## Format 4: Feather (Apache Arrow IPC)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 4: FEATHER - Apache Arrow IPC Format")
print("=" * 80)

print("\n📝 Overview:")
print("   - Designed for fast DataFrame I/O")
print("   - Language-agnostic (R, Python, etc.)")
print("   - Columnar format")
print("   - Zero-copy reads")

try:
    # Save as Feather
    sample_data.to_feather('products.feather')
    print("\n✅ Saved: products.feather")
    
    # Read back
    feather_data = pd.read_feather('products.feather')
    print(f"✅ Read back: {len(feather_data)} records")
    
    # Feather v2 with compression
    sample_data.to_feather('products_compressed.feather', compression='lz4')
    print("✅ Saved with LZ4 compression")
    
    print("\n💡 Use Cases:")
    print("   ✓ Temporary file storage")
    print("   ✓ Inter-process communication")
    print("   ✓ R ↔ Python data exchange")
    print("   ✓ Fast prototyping")
    
    print("\n⚖️ Pros vs Cons:")
    print("   PROS:")
    print("   + Extremely fast")
    print("   + Language-agnostic")
    print("   + Preserves data types")
    print("   + Zero-copy reads")
    print("   CONS:")
    print("   - Limited compression")
    print("   - No query capabilities")
    print("   - Less mature than Parquet")
    print("   - Not for long-term storage")

except Exception as e:
    print(f"\n⚠️  Feather error: {e}")


# ## Format 5: SQLite Database

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 5: SQLite - Embedded Relational Database")
print("=" * 80)

print("\n📝 Overview:")
print("   - Full SQL database in a single file")
print("   - No server required")
print("   - ACID transactions")
print("   - Cross-platform")

# Create SQLite database
conn = sqlite3.connect('ecommerce.db')

# Save DataFrame to SQLite
sample_data.to_sql('products', conn, if_exists='replace', index=False)
print("\n✅ Created SQLite database: ecommerce.db")
print("✅ Saved table: products")

# Create additional tables
high_rated = sample_data[sample_data['average_rating'] >= 4.7]
high_rated.to_sql('premium_products', conn, if_exists='replace', index=False)
print("✅ Created table: premium_products")

# Execute SQL queries
query = """
SELECT category, 
       COUNT(*) as product_count,
       AVG(price) as avg_price,
       AVG(average_rating) as avg_rating
FROM products
GROUP BY category
ORDER BY avg_price DESC
"""

category_stats = pd.read_sql_query(query, conn)
print("\n📊 SQL Query Results (Category Statistics):")
print(category_stats.to_string(index=False))

# Complex JOIN query
conn.execute("""
CREATE TABLE IF NOT EXISTS sales (
    product_id TEXT,
    quantity INTEGER,
    revenue REAL,
    sale_date DATE
)
""")

# Insert sample sales data
sales_data = pd.DataFrame({
    'product_id': sample_data['product_id'].sample(20).values,
    'quantity': np.random.randint(1, 100, 20),
    'revenue': np.random.uniform(100, 10000, 20),
    'sale_date': pd.date_range('2024-01-01', periods=20, freq='D')
})
sales_data.to_sql('sales', conn, if_exists='replace', index=False)

# JOIN query
join_query = """
SELECT p.product_id, p.title, p.category, 
       SUM(s.quantity) as total_quantity,
       SUM(s.revenue) as total_revenue
FROM products p
JOIN sales s ON p.product_id = s.product_id
GROUP BY p.product_id, p.title, p.category
ORDER BY total_revenue DESC
LIMIT 10
"""

top_sellers = pd.read_sql_query(join_query, conn)
print("\n📊 Top 10 Products by Revenue:")
print(top_sellers.to_string(index=False))

conn.close()

print("\n💡 Use Cases:")
print("   ✓ Application databases")
print("   ✓ Data warehousing (small scale)")
print("   ✓ Analytics with SQL queries")
print("   ✓ Mobile/embedded applications")
print("   ✓ Testing and prototyping")

print("\n⚖️ Pros vs Cons:")
print("   PROS:")
print("   + Full SQL support")
print("   + No server setup")
print("   + ACID compliant")
print("   + Indexes and views")
print("   + Built into Python")
print("   CONS:")
print("   - Single writer limitation")
print("   - Not for massive datasets")
print("   - No user management")
print("   - Limited concurrent access")


# ## Format 6: Apache Avro

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 6: AVRO - Apache Avro Binary Format")
print("=" * 80)

print("\n📝 Overview:")
print("   - Binary format with schema")
print("   - Row-based storage")
print("   - Schema evolution support")
print("   - Hadoop ecosystem integration")

try:
    from fastavro import writer, reader
    
    # Define Avro schema
    schema = {
        'type': 'record',
        'name': 'Product',
        'fields': [
            {'name': 'product_id', 'type': 'string'},
            {'name': 'title', 'type': 'string'},
            {'name': 'price', 'type': 'double'},
            {'name': 'average_rating', 'type': 'double'},
            {'name': 'review_count', 'type': 'int'},
            {'name': 'category', 'type': 'string'},
            {'name': 'in_stock', 'type': 'boolean'}
        ]
    }
    
    # Convert DataFrame to records
    records = sample_data.head(10).to_dict('records')
    
    # Write Avro file
    with open('products.avro', 'wb') as out:
        writer(out, schema, records)
    
    print("\n✅ Saved: products.avro with schema")
    
    # Read Avro file
    with open('products.avro', 'rb') as fo:
        avro_reader = reader(fo)
        avro_records = [record for record in avro_reader]
    
    print(f"✅ Read back: {len(avro_records)} records")
    
    print("\n💡 Use Cases:")
    print("   ✓ Hadoop/Spark data pipelines")
    print("   ✓ Message queues (Kafka)")
    print("   ✓ RPC frameworks")
    print("   ✓ Data serialization")
    
    print("\n⚖️ Pros vs Cons:")
    print("   PROS:")
    print("   + Schema evolution")
    print("   + Compact binary format")
    print("   + Language-agnostic")
    print("   + Self-describing")
    print("   CONS:")
    print("   - Requires schema definition")
    print("   - Row-based (slower for analytics)")
    print("   - Less adoption than Parquet")

except ImportError:
    print("\n⚠️  Avro requires 'fastavro' package: pip install fastavro")
    print("   Schema example shown above would work with fastavro installed")


# ## Format 7: XML (Extensible Markup Language)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 7: XML - Extensible Markup Language")
print("=" * 80)

print("\n📝 Overview:")
print("   - Hierarchical markup language")
print("   - Self-documenting")
print("   - Industry standard (healthcare, finance)")
print("   - Verbose but flexible")

try:
    import xml.etree.ElementTree as ET
    
    # Create XML structure
    root = ET.Element('products')
    
    for _, row in sample_data.head(5).iterrows():
        product = ET.SubElement(root, 'product')
        product.set('id', row['product_id'])
        
        ET.SubElement(product, 'title').text = row['title']
        ET.SubElement(product, 'price').text = str(row['price'])
        ET.SubElement(product, 'rating').text = str(row['average_rating'])
        ET.SubElement(product, 'category').text = row['category']
        ET.SubElement(product, 'in_stock').text = str(row['in_stock'])
    
    # Write XML file
    tree = ET.ElementTree(root)
    tree.write('products.xml', encoding='utf-8', xml_declaration=True)
    print("\n✅ Saved: products.xml")
    
    # Pandas can also read/write XML (Python 3.9+)
    try:
        sample_data.head(5).to_xml('products_pandas.xml', index=False)
        print("✅ Saved using pandas.to_xml()")
        
        # Read back
        xml_df = pd.read_xml('products_pandas.xml')
        print(f"✅ Read back: {len(xml_df)} records")
    except AttributeError:
        print("⚠️  pandas.to_xml() requires pandas >= 1.3.0")
    
    print("\n💡 Use Cases:")
    print("   ✓ Enterprise data exchange")
    print("   ✓ SOAP web services")
    print("   ✓ Configuration files")
    print("   ✓ Document storage")
    print("   ✓ Healthcare (HL7, FHIR)")
    
    print("\n⚖️ Pros vs Cons:")
    print("   PROS:")
    print("   + Industry standard")
    print("   + Hierarchical structure")
    print("   + Schema validation (XSD)")
    print("   + Extensive tooling")
    print("   CONS:")
    print("   - Very verbose")
    print("   - Large file sizes")
    print("   - Slower parsing")
    print("   - Complex to work with")

except Exception as e:
    print(f"\n⚠️  XML error: {e}")


# ## Format 8: MessagePack

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 8: MessagePack - Efficient Binary Serialization")
print("=" * 80)

print("\n📝 Overview:")
print("   - Binary JSON alternative")
print("   - Smaller and faster than JSON")
print("   - Multiple language support")
print("   - Streaming capable")

try:
    import msgpack
    
    # Convert to dict and serialize
    data_dict = sample_data.head(10).to_dict('records')
    
    # Pack to MessagePack
    packed = msgpack.packb(data_dict)
    
    with open('products.msgpack', 'wb') as f:
        f.write(packed)
    
    print(f"\n✅ Saved: products.msgpack ({len(packed)} bytes)")
    
    # Unpack
    with open('products.msgpack', 'rb') as f:
        unpacked = msgpack.unpackb(f.read())
    
    print(f"✅ Read back: {len(unpacked)} records")
    
    # Compare sizes
    import os
    json_size = os.path.getsize('products.json')
    msgpack_size = os.path.getsize('products.msgpack')
    print(f"\n📊 Size Comparison:")
    print(f"   JSON: {json_size:,} bytes")
    print(f"   MessagePack: {msgpack_size:,} bytes")
    print(f"   Reduction: {(1 - msgpack_size/json_size)*100:.1f}%")
    
    print("\n💡 Use Cases:")
    print("   ✓ Network protocols")
    print("   ✓ IPC (inter-process communication)")
    print("   ✓ Cache storage (Redis)")
    print("   ✓ Real-time applications")
    
    print("\n⚖️ Pros vs Cons:")
    print("   PROS:")
    print("   + Faster than JSON")
    print("   + Smaller than JSON")
    print("   + Binary format")
    print("   + Streaming support")
    print("   CONS:")
    print("   - Not human-readable")
    print("   - Less widespread than JSON")
    print("   - Requires library")

except ImportError:
    print("\n⚠️  MessagePack requires 'msgpack' package: pip install msgpack")


# ## Format 9: Protocol Buffers (protobuf)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 9: Protocol Buffers - Google's Data Interchange Format")
print("=" * 80)

print("\n📝 Overview:")
print("   - Google's binary serialization")
print("   - Strongly typed with schema")
print("   - Very efficient and fast")
print("   - Used in gRPC")

print("\n💡 Use Cases:")
print("   ✓ gRPC microservices")
print("   ✓ Mobile applications")
print("   ✓ High-performance systems")
print("   ✓ Google services")

print("\n⚖️ Pros vs Cons:")
print("   PROS:")
print("   + Extremely efficient")
print("   + Strong typing")
print("   + Code generation")
print("   + Backward compatibility")
print("   CONS:")
print("   - Requires schema (.proto)")
print("   - Not human-readable")
print("   - Steeper learning curve")
print("   - Compilation step needed")

print("\n📝 Example Schema (.proto):")
proto_example = '''
syntax = "proto3";

message Product {
    string product_id = 1;
    string title = 2;
    double price = 3;
    double average_rating = 4;
    int32 review_count = 5;
    string category = 6;
    bool in_stock = 7;
}
'''
print(proto_example)


# ## Format 10: YAML (YAML Ain't Markup Language)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 10: YAML - Human-Friendly Data Serialization")
print("=" * 80)

print("\n📝 Overview:")
print("   - Human-readable configuration format")
print("   - Superset of JSON")
print("   - Indentation-based")
print("   - Comments supported")

try:
    import yaml
    
    # Convert sample data to YAML
    yaml_data = {
        'metadata': {
            'total_products': len(sample_data),
            'categories': sample_data['category'].unique().tolist(),
            'date_range': {
                'start': str(sample_data['last_updated'].min()),
                'end': str(sample_data['last_updated'].max())
            }
        },
        'sample_products': sample_data.head(3).to_dict('records')
    }
    
    with open('products.yaml', 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    
    print("\n✅ Saved: products.yaml")
    
    # Read back
    with open('products.yaml', 'r') as f:
        loaded_yaml = yaml.safe_load(f)
    
    print(f"✅ Read back: {len(loaded_yaml)} top-level keys")
    
    print("\n💡 Use Cases:")
    print("   ✓ Configuration files")
    print("   ✓ CI/CD pipelines (GitHub Actions)")
    print("   ✓ Docker Compose")
    print("   ✓ Kubernetes manifests")
    print("   ✓ Ansible playbooks")
    
    print("\n⚖️ Pros vs Cons:")
    print("   PROS:")
    print("   + Very readable")
    print("   + Comments supported")
    print("   + Less verbose than JSON/XML")
    print("   + Native data types")
    print("   CONS:")
    print("   - Whitespace-sensitive")
    print("   - Slower parsing")
    print("   - Security concerns (safe_load)")
    print("   - Not for large datasets")

except ImportError:
    print("\n⚠️  YAML requires 'pyyaml' package: pip install pyyaml")


# ## Format 11: ORC (Optimized Row Columnar)

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 11: ORC - Optimized Row Columnar")
print("=" * 80)

print("\n📝 Overview:")
print("   - Columnar storage format")
print("   - Designed for Hadoop/Hive")
print("   - Better compression than Parquet")
print("   - Built-in indexes")

print("\n💡 Use Cases:")
print("   ✓ Hive data warehouses")
print("   ✓ Big data analytics")
print("   ✓ Hadoop ecosystem")
print("   ✓ Data lakes")

print("\n⚖️ Pros vs Cons:")
print("   PROS:")
print("   + Excellent compression")
print("   + Fast reads")
print("   + Built-in statistics")
print("   + Predicate pushdown")
print("   CONS:")
print("   - Less ecosystem support than Parquet")
print("   - Hive-centric")
print("   - Complex implementation")

print("\n📝 Code Example (requires pyarrow):")
print("""
import pyarrow as pa
import pyarrow.orc as orc

# Write ORC
table = pa.Table.from_pandas(sample_data)
orc.write_table(table, 'products.orc')

# Read ORC
orc_table = orc.read_table('products.orc')
df = orc_table.to_pandas()
""")


# ## Format 12: Delta Lake

print("\n" + "🔹 " + "=" * 76)
print("FORMAT 12: Delta Lake - ACID Transactions for Data Lakes")
print("=" * 80)

print("\n📝 Overview:")
print("   - ACID transactions on data lakes")
print("   - Time travel (version control)")
print("   - Schema evolution")
print("   - Built on Parquet")

print("\n💡 Use Cases:")
print("   ✓ Data lakes with ACID")
print("   ✓ Streaming + batch processing")
print("   ✓ ML feature stores")
print("   ✓ Data versioning")

print("\n⚖️ Pros vs Cons:")
print("   PROS:")
print("   + ACID transactions")
print("   + Time travel")
print("   + Schema enforcement")
print("   + Unified batch/streaming")
print("   CONS:")
print("   - Requires Delta Lake library")
print("   - Overhead for small datasets")
print("   - Complex setup")

print("\n📝 Code Example (requires delta-spark):")
print("""
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

# Configure Spark with Delta
spark = configure_spark_with_delta_pip(SparkSession.builder).getOrCreate()

# Write Delta table
sample_data.to_parquet('delta_table', engine='pyarrow')

# Read with time travel
df = spark.read.format('delta').option('versionAsOf', 0).load('delta_table')
""")


# # PART 2: DATA FORMAT COMPARISON

print("\n" + "=" * 80)
print("PART 2: DATA FORMAT COMPARISON")
print("=" * 80)

import os

# Compare file sizes
formats_comparison = []

file_formats = [
    ('CSV', 'products.csv', 'Text'),
    ('JSON', 'products.json', 'Text'),
    ('Pickle', 'products.pkl', 'Binary'),
    ('Feather', 'products.feather', 'Binary'),
    ('Parquet', 'products.parquet', 'Binary'),
    ('SQLite', 'ecommerce.db', 'Binary'),
    ('MessagePack', 'products.msgpack', 'Binary')
]

# Create CSV and Parquet for comparison
sample_data.to_csv('products.csv', index=False)
sample_data.to_parquet('products.parquet', index=False)

print("\n📊 FILE SIZE COMPARISON:\n")
print(f"{'Format':<15} {'Size (KB)':<12} {'Type':<10} {'Compression'}")
print("-" * 55)

for name, filename, file_type in file_formats:
    if os.path.exists(filename):
        size_kb = os.path.getsize(filename) / 1024
        compression = "✓" if file_type == 'Binary' else "✗"
        formats_comparison.append({
            'format': name,
            'size_kb': size_kb,
            'type': file_type
        })
        print(f"{name:<15} {size_kb:>10.2f}  {file_type:<10} {compression:^12}")

# Create comparison DataFrame
comparison_df = pd.DataFrame(formats_comparison)
if not comparison_df.empty:
    print(f"\n💡 Most Efficient: {comparison_df.loc[comparison_df['size_kb'].idxmin(), 'format']}")
    print(f"   Size: {comparison_df['size_kb'].min():.2f} KB")


# # PART 3: FORMAT SELECTION GUIDE

print("\n" + "=" * 80)
print("PART 3: FORMAT SELECTION GUIDE")
print("=" * 80)

selection_guide = """
┌─────────────────────┬──────────────────────────────────────────────┐
│ Use Case            │ Recommended Format                           │
├─────────────────────┼──────────────────────────────────────────────┤
│ Data Exchange       │ JSON (universal), CSV (simple)               │
│ API Responses       │ JSON, MessagePack (performance)              │
│ Configuration       │ YAML (readable), JSON (simple)               │
│ Data Archival       │ Parquet (analytics), Avro (Hadoop)          │
│ ML Models           │ Pickle (Python), ONNX (cross-platform)      │
│ Big Data Analytics  │ Parquet, ORC, Delta Lake                    │
│ Streaming Data      │ Avro, Protocol Buffers, JSONL               │
│ Mobile Apps         │ Protocol Buffers, MessagePack               │
│ Data Warehousing    │ Parquet, ORC, Delta Lake                    │
│ Web Applications    │ JSON, MessagePack                           │
│ IoT/Sensors         │ Protocol Buffers, MessagePack, Avro         │
│ Scientific Data     │ HDF5, NetCDF                                │
│ Temporary Storage   │ Feather, Pickle                             │
│ Enterprise Systems  │ XML, Parquet, Avro                          │
└─────────────────────┴──────────────────────────────────────────────┘

🎯 QUICK DECISION TREE:

1. Need human readability?
   YES → JSON, YAML, CSV
   NO  → Continue

2. Need cross-language support?
   YES → JSON, Parquet, Avro, Protocol Buffers
   NO  → Pickle (Python-only is fine)

3. Dataset size > 1GB?
   YES → Parquet, ORC, Delta Lake
   NO  → Continue

4. Need schema evolution?
   YES → Avro, Protocol Buffers, Delta Lake
   NO  → Continue

5. Need ACID transactions?
   YES → SQLite (small), Delta Lake (large)
   NO  → Continue

6. Primary use is analytics?
   YES → Parquet (columnar)
   NO  → Avro, MessagePack (row-based)

7. Real-time/streaming data?
   YES → Avro, Protocol Buffers, MessagePack
   NO  → Standard formats (CSV, JSON, Parquet)
"""

print(selection_guide)


print("\n" + "=" * 80)
print("FORMATS DEMONSTRATION COMPLETE!")
print("=" * 80)

print("\n📁 Files Created:")
created_files = [
    'products.json', 'products_split.json', 'products.jsonl',
    'products.pkl', 'complex_object.pkl',
    'products.feather', 'products_compressed.feather',
    'ecommerce.db',
    'products.xml', 'products.yaml',
    'products.msgpack',
    'products.csv', 'products.parquet'
]

for i, filename in enumerate(created_files, 1):
    if os.path.exists(filename):
        size = os.path.getsize(filename) / 1024
        print(f"   {i:2d}. {filename:<30} ({size:>8.2f} KB)")

print("\n✅ All format demonstrations complete!")
print("📚 Ready to explore Python APIs and SDKs in the next section!")
