# Compiler
FC = nvfortran

# Common compiler flags
FFLAGS = -mp=gpu -acc -gpu=mem:separate  -stdpar=gpu

# List of program names (without extension)
# BROKEN = test_memcpyB test_memcpyD
PROGRAMS = test_memcpyA test_memcpyC test_memcpyF test_memcpyG

# Default target
all: $(PROGRAMS)

# Pattern rule: build executable from .F90 file
%: %.F90
	$(FC) $(FFLAGS) -o $@ $<

# Clean target
clean:
	rm -f $(PROGRAMS) *.o *.mod
