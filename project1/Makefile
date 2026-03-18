CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Iinclude

SRC_DIR = src
OBJ_DIR = build
TARGET = search

SRCS = \
	$(SRC_DIR)/main.cpp \
	$(SRC_DIR)/dataset.cpp \
	$(SRC_DIR)/ivfflat.cpp \
	$(SRC_DIR)/utils.cpp

OBJS = $(SRCS:$(SRC_DIR)/%.cpp=$(OBJ_DIR)/%.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(OBJ_DIR) $(TARGET)
