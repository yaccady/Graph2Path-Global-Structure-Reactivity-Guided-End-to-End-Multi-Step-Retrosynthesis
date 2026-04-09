import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from retrosynformer.data import RouteDataset
import pandas as pd
import argparse


def create_route_pickle(
    route_path,
    building_block_path,
    template_library,
    templates_path,
    save_routes_pickle_path,
):
    route_dataset = RouteDataset(
        routes_path=route_path,
        building_block_path=building_block_path,
        templates_path=templates_path,
        template_library=template_library,
    )

    data = route_dataset.create_route_data()
    print(data)
    data.to_json(save_routes_pickle_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Program level arguments
    parser.add_argument(
        "-r",
        "--route_path",
        type=str,
        help="The path and filename of the file with routes to use",
    )
    parser.add_argument(
        "-bb",
        "--building_block_path",
        type=str,
        help="The path and filename of the building block file to use",
    )
    parser.add_argument(
        "-tl",
        "--template_library_path",
        type=str,
        help="The path and filename of the template library file to use",
    )
    parser.add_argument(
        "-t",
        "--templates_path",
        type=str,
        help="The path and filename of the templates file to use",
    )
    parser.add_argument(
        "-s",
        "--save_path",
        type=str,
        help="The path and filename where to save data as pickle.",
    )

    args = parser.parse_args()

    create_route_pickle(
        route_path=args.route_path,
        building_block_path=args.building_block_path,
        template_library=args.template_library_path,
        templates_path=args.templates_path,
        save_routes_pickle_path=args.save_path,
    )
'''
export PYTHONPATH=$PYTHONPATH:/home/aita130/Syn2.0            # 调成你项目根
python data/process_routes.py \
  --route_path data/1000s_new/uspto_routes_top1000.pickle \
  --building_block_path data/1000s_new/building_blocks_uspto_top1000_templates.csv \
  --template_library_path data/the_other/uspto_template_library_used_corrected_completed.csv \
  --templates_path data/1000s_new/uspto_routes_top1000_general_templates.pickle \
  --save_path data/final_data/2_uspto_routes_processed.json

python data/process_routes.py --route_path data/2s/uspto_routes_top_test_.pickle --building_block_path data/2s/building_blocks_uspto_top1000_templates.csv --template_library_path data/the_other/uspto_template_library_used_corrected_completed.csv --templates_path data/2s/uspto_routes_top1000_general_templates.pickle --save_path data/final_data/test_uspto_routes_processed.json

  

python data/process_routes.py \
  --route_path data/1000s/uspto_routes_top1000.pickle \
  --building_block_path data/1000s/building_blocks_uspto_top1000_templates.csv \
  --template_library_path data/the_other/uspto_template_library_corrr_all.csv \
  --templates_path data/1000s/uspto_routes_top1000_general_templates.pickle \
  --save_path data/final_data/1_uspto_routes_processed.json 
'''