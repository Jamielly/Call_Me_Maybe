# **************************************************************************** #
#                                                                              #
#                                                         :::      ::::::::    #
#    Makefile                                           :+:      :+:    :+:    #
#                                                     +:+ +:+         +:+      #
#    By: jamsilva <jamsilva@student.42.fr>          +#+  +:+       +#+         #
#                                                 +#+#+#+#+#+   +#+            #
#    Created: 2026/11/12 09:54:50 by jamsilva          #+#    #+#              #
#    Updated: 2026/12/08 15:20:46 by jamsilva         ###   ########.fr        #
#                                                                              #
# **************************************************************************** #


ARGS = --functions_definition data/input/functions_definition.json \
	--input data/input/function_calling_tests.json \
	--output data/output/function_calls.json

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs

export UV_CACHE_DIR = $(CURDIR)/.cache/uv
export HF_HOME = $(CURDIR)/.cache/huggingface
export UV_LINK_MODE = copy

all: install run

install:
			uv sync
			uv pip install -e ./llm_sdk

run:
			uv run python -m src $(ARGS)
debug:
			uv run python -m pdb -m src $(ARGS)

lint:
	uv run flake8 src
	uv run mypy src $(MYPY_FLAGS)

lint-strict:
	uv run flake8 src
	uv run mypy --strict --ignore-missing-imports src

clean:
			find . -type d -name "__pycache__" -exec rm -rf {} +
			find . -type d -name ".mypy_cache" -exec rm -rf {} +
			find . -type d -name ".pytest_cache" -exec rm -rf {} +
			find . -type f -name "*.pyc" -delete
			rm -rf data/output/

fclean: clean
	rm -rf data/output/ .venv

cache:
	@echo "UV_CACHE_DIR: $(UV_CACHE_DIR)"
	@echo "HF_HOME: $(HF_HOME)"

re:	fclean all

.PHONY: all install run debug clean fclean re lint lint-strict cache

.PHONY: all install run debug clean fclean re lint lint-strict
