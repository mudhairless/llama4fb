COMPILER = fbc
COMPILE_OPTS = -i inc -i vendor/fbejson/inc -g -w all
LIB_OPTS = -lib
LIB = lib/libllama_fb.a
all: $(LIB)

$(LIB): src/llama_fb.bas inc/llama_fb.bi
	mkdir -p lib
	$(COMPILER) $(LIB_OPTS) -x $(LIB) src/llama_fb.bas $(COMPILE_OPTS)

clean:
	rm -f $(LIB) src/*.o

.PHONY: all clean
