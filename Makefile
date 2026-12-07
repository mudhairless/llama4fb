COMPILER = fbc
COMPILE_OPTS = -i inc -i vendor/fbejson/inc -g -w all
LIB_OPTS = -lib
LIB = lib/libllama_fb.a
FBEJSON_SRC = vendor/fbejson/src/array.bas vendor/fbejson/src/object.bas vendor/fbejson/src/pair.bas vendor/fbejson/src/value.bas

all: $(LIB)

$(LIB): src/llama_fb.bas inc/llama_fb.bi
	mkdir -p lib
	$(COMPILER) $(LIB_OPTS) -x $(LIB) src/llama_fb.bas $(FBEJSON_SRC) $(COMPILE_OPTS)

clean:
	rm -f $(LIB) src/*.o

.PHONY: all clean
