#!/bin/bash
sudo docker exec -it ollama_service ollama pull gpt-oss:20b
sudo docker exec -it ollama_service ollama pull llava
sudo docker exec -it ollama_service ollama pull mxbai-embed-large:latest