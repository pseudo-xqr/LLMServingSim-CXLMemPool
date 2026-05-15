# #!/bin/bash

# BASE_CMD1="python main.py --cluster-config cluster_config/ece511/single_node_pd_instance.json --fp 8 --block-size 16 --dataset dataset/example_trace.jsonl --log-interval 1.0 --log-level WARNING --max-num-batched-tokens 0 --scheduling-policy mooncake"

# for n in 10 30 50 100; do
#   rm -rf astra-sim/inputs/trace/H100/meta-llama/Llama-3.1-70B/
#   rm -rf astra-sim/inputs/workload/H100/meta-llama/Llama-3.1-70B/
#   OUT1="output/ece511/single_node_pd_instance${n}.csv"
#   echo "Running num-req=$n -> $OUT1"
#   $BASE_CMD1 --num-req "$n" --output "$OUT1"
# done

# for n in 10 20 50 100 200 400 800 1000; do
#     OUTFILE="output/ece511/ece511"
#     THRESH="1.5"

#     BASE_CMD3="python main.py \
#         --fp 8 --block-size 16 \
#         --cluster-config cluster_config/ece511/ECE511_Mooncake_multinodes_cxl.json \
#         --scheduling-policy mooncake --kvcache-balancing-threshold ${THRESH} \
#         --mooncake-allocation-strategy free_ratio_first \
#         --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#         --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#         --log-level INFO"

#     $BASE_CMD3 --num-req "$n" --output "$OUTFILE-$n-mooncake-cxl.csv"

#     BASE_CMD1="python main.py \
#         --fp 8 --block-size 16 \
#         --cluster-config cluster_config/ece511/ECE511_Mooncake_multinodes.json \
#         --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#         --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#         --log-level INFO"

#     $BASE_CMD1 --num-req "$n" --output "$OUTFILE-$n-baseline.csv"

#     BASE_CMD2="python main.py \
#         --fp 8 --block-size 16 \
#         --cluster-config cluster_config/ece511/ECE511_Mooncake_multinodes.json \
#         --scheduling-policy mooncake --kvcache-balancing-threshold ${THRESH} \
#         --mooncake-allocation-strategy free_ratio_first \
#         --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#         --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#         --log-level INFO"

#     $BASE_CMD2 --num-req "$n" --output "$OUTFILE-$n-mooncake.csv"
# done

# python main.py \
#     --fp 16 --block-size 16 \
#     --cluster-config cluster_config/ece511/ECE511_Mooncake_multinodes_cxl.json \
#     --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#     --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#     --log-level INFO --num-req 100 --output "cxl-mooncake.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_Mooncake_multinodes.json \
#    --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --log-level INFO --num-req 100 --output "cpu-mooncake.csv"

# for dataset in hit0 hit25 hit50 hit75 hit100; do
#    python main.py \
#       --fp 16 --block-size 16 \
#       --cluster-config cluster_config/ece511/ECE511_multinodes_llama3-8B.json \
#       --dataset dataset/${dataset}.jsonl --max-num-batched-tokens 0 \
#       --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#       --mooncake-allocation-strategy free_ratio_first \
#       --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#       --log-level WARNING --num-req 100 --output "${dataset}.csv"
# done

# ##########
# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_multinodes_llama3-8B.json \
#    --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 100 --output "cpu-mooncake.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_multinodes_llama3-8B_cxl.json \
#    --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#    --num-req 100 --output "cxl-mooncake.csv"

# ##########
# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B.json \
#    --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 100 --output "cpu-default.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_multinodes_llama3-8B_cxl.json \
#    --dataset dataset/synth_req1000_prefix_4groups.jsonl --max-num-batched-tokens 0 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#    --num-req 100 --output "cxl-default.csv"


# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes4_llama3-8B.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 0 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 100 --output "cpu-mooncake-4nodes.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl --max-num-batched-tokens 0 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 100 --output "cpu-mooncake-8nodes.csv"

### Default scheduler ###
# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes4_llama3-8B.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 25 --output "cpu-default-4nodes.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 25 --output "cpu-default-8nodes.csv"


### [Mooncake] Scalability test ###
python main.py \
   --fp 16 --block-size 16 \
   --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B.json \
   --dataset dataset/loogle_wiki_qa_req512_rate20.jsonl \
   --max-num-batched-tokens 16384 \
   --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
   --mooncake-allocation-strategy free_ratio_first \
   --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
   --num-req 25 --output "cpu-mooncake-8nodes-rate20.csv"

python main.py \
   --fp 16 --block-size 16 \
   --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B_cxl.json \
   --dataset dataset/loogle_wiki_qa_req512_rate20.jsonl \
   --max-num-batched-tokens 16384 \
   --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
   --mooncake-allocation-strategy free_ratio_first \
   --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
   --num-req 25 --output "cxl-mooncake-8nodes-rate20.csv"

### Mooncake ###
# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B_cxl.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#    --num-req 25 --output "cxl-mooncake-8nodes.csv"


# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes4_llama3-8B.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 25 --output "cpu-mooncake-4nodes.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes4_llama3-8B_cxl.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --scheduling-policy mooncake --kvcache-balancing-threshold 1.5 \
#    --mooncake-allocation-strategy free_ratio_first \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#    --num-req 25 --output "cxl-mooncake-4nodes.csv"

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CPU \
#    --num-req 50

# python main.py \
#    --fp 16 --block-size 16 \
#    --cluster-config cluster_config/ece511/ECE511_nodes8_llama3-8B_cxl.json \
#    --dataset dataset/loogle_wiki_qa_req512_rate10.jsonl \
#    --max-num-batched-tokens 16384 \
#    --enable-prefix-caching --enable-prefix-sharing --prefix-storage CXL \
#    --num-req 50