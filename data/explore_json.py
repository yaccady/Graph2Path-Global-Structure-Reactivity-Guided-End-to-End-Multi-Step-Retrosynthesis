import json

def main(json_path):
    """
    加载一个JSON文件并打印其顶层结构的摘要。
    - 如果是字典，打印键的数量和所有键名。
    - 如果是列表，只打印其长度。
    - 否则，打印值的类型。
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"错误: 文件未找到 '{json_path}'")
        return
    except json.JSONDecodeError:
        print(f"错误: 无法解析JSON文件 '{json_path}'")
        return

    if isinstance(data, dict):
        keys = ", ".join(data.keys())
        print(f"dict with {len(data)} keys: {keys}")
    elif isinstance(data, list):
        print(f"list with {len(data)} items")
    else:
        print(f"The root object is a {type(data).__name__}")

if __name__ == "__main__":
    # 请确保这个路径是正确的
    main("final_data/2_uspto_routes_processed_center.json")  