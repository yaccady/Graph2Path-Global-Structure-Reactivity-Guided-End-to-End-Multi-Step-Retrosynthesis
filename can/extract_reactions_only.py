#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提取selected_routes.json中的反应
输出格式：
- dict: 原始路径信息
- reaction: 反应数据，每组包含路径索引、反应数量、所有反应
"""

import json
from typing import List, Dict, Any
from tqdm import tqdm


def extract_reactions_from_path(path_data: Dict, path_index: int) -> List[Dict]:
    """从路径中深度优先提取所有反应"""
    reactions = []
    
    def extract_from_node(node):
        """递归提取节点中的反应"""
        if node.get('type') == 'reaction' and 'metadata' in node:
            metadata = node['metadata']
            original_smiles = metadata.get('smiles', '')
            
            if original_smiles:
                reactions.append({
                    #'path_index': path_index,
                    'original_smiles': original_smiles,
                    #'metadata': metadata
                })
        
        # 递归处理子节点
        if 'children' in node:
            for child in node['children']:
                extract_from_node(child)
    
    extract_from_node(path_data)
    return reactions

def process_routes(input_file: str, output_file: str) -> None:
    """
    处理路径数据，提取所有反应
    
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
    """
    print(f"开始处理 {input_file}...")
    
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        original_routes = json.load(f)
    
    print(f"读取到 {len(original_routes)} 条路径")
    
    # 存储结果
    result = {
        'dict': original_routes,  # 第一部分：原始路径数据
        'reaction': []  # 第二部分：反应数据
    }
    
    # 处理每条路径
    for path_index, path_data in enumerate(tqdm(original_routes, desc="处理路径")):
        # 提取该路径的所有反应
        path_reactions = extract_reactions_from_path(path_data, path_index)
        
        # 构建该路径的反应组数据
        path_group = {
            'path_index': path_index,
            'total_reactions': len(path_reactions),
            'reactions': path_reactions
        }
        
        # 添加到结果中
        result['reaction'].append(path_group)
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n处理完成！结果保存到 {output_file}")
    print(f"总共处理了 {len(result['reaction'])} 条路径")
    
    # 统计信息
    total_reactions = sum(group['total_reactions'] for group in result['reaction'])
    print(f"总共提取了 {total_reactions} 个反应")

def main():
    """主函数"""
    input_file = "all_routes/all_routes.json"
    output_file = "all_routes/routes_with_reactions.json"
    
    process_routes(input_file, output_file)

if __name__ == "__main__":
    main() 