! nvfortran -mp=gpu -acc -gpu=mem:separate  -stdpar=gpu test_memcpyG.F90 -o ./test_memcpyG
program test_memcpy_nvfortran
    use omp_lib
    use iso_c_binding
    implicit none

    integer, parameter :: N = 100
    real, allocatable :: A(:), B(:), C(:), D(:), E(:)
    real, pointer :: dA(:), dB(:), dC(:), dD(:), dE(:)
    type(c_ptr) :: dA_raw, dB_raw, dC_raw, dD_raw, dE_raw
    integer :: dev, host, ierr, i
    integer(c_size_t) :: bytes

    dev  = omp_get_default_device()
    host = omp_get_initial_device()


    allocate(A(N))
    allocate(B(N))
    allocate(C(N))
    allocate(D(N))
    allocate(E(N))
    A=0.0
    B=1.0
    C=2.0
    D=3.0
    E=4.0


    print *,'Before the enter data clause'
    ! Host -> device memcpy
    !$omp target data map(tofrom:A(1:N),B(1:N),C(1:N),D(1:N),E(1:N))



    print *,'Loop A'
    !$acc parallel loop 
    do i = 1, N
        A(i) = 10. + A(i)
    end do

    print *,'Loop B'
    !$acc parallel loop deviceptr(dB)
    do i = 1, N
        B(i) = 20. + B(i)
    end do

    print *,'Loop C'
    !$omp target teams distribute parallel do
    do i = 1, N
        C(i) = 30. + C(i)
    end do

    print *,'Loop D'
    !$omp target teams distribute parallel do is_device_ptr(dD)
    do i = 1, N
        D(i) = 40. + D(i)
    end do

    print *,'Loop E'
    do concurrent(i=1:N)
        E(i) = 50. + E(i)
    enddo

    print *, "A(7) before copy back:", A(7)
    print *, "B(7) before copy back:", B(7)
    print *, "C(7) before copy back:", C(7)
    print *, "D(7) before copy back:", D(7)
    print *, "E(7) before copy back:", E(7)


    ! Device -> host memcpy
    !$omp end target data


    print *, "A(7) after copy back:", A(7)
    print *, "B(7) after copy back:", B(7)
    print *, "C(7) after copy back:", C(7)
    print *, "D(7) after copy back:", D(7)
    print *, "E(7) after copy back:", E(7)

    deallocate(A)
    deallocate(B)
    deallocate(C)
    deallocate(D)
    deallocate(E)

end program test_memcpy_nvfortran


