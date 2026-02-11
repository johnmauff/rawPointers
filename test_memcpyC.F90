! nvfortran -mp=gpu -acc -stdpar=gpu test_memcpyA.F90 -o ./test_memcpyA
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


    bytes = N * c_sizeof(A(1))

    ! Allocate device memory
    dA_raw = omp_target_alloc(bytes, dev)
    dB_raw = omp_target_alloc(bytes, dev)
    dC_raw = omp_target_alloc(bytes, dev)
    dD_raw = omp_target_alloc(bytes, dev)
    dE_raw = omp_target_alloc(bytes, dev)

    ! Associate host pointers with device memory
    ierr = omp_target_associate_ptr(c_loc(A(1)), dA_raw, bytes, 0_c_size_t, dev)
    ierr = omp_target_associate_ptr(c_loc(B(1)), dB_raw, bytes, 0_c_size_t, dev)
    ierr = omp_target_associate_ptr(c_loc(C(1)), dC_raw, bytes, 0_c_size_t, dev)
    ierr = omp_target_associate_ptr(c_loc(D(1)), dD_raw, bytes, 0_c_size_t, dev)
    ierr = omp_target_associate_ptr(c_loc(E(1)), dE_raw, bytes, 0_c_size_t, dev)

    ! Host -> device memcpy
    !$omp target update to(A(1:N),B(1:N),C(1:N),D(1:N),E(1:N))


    if (ierr /= 0) print *, "Memcpy failed!"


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
    !$omp target update from(A(1:N),B(1:N),C(1:N),D(1:N),E(1:N))


    print *, "A(7) after copy back:", A(7)
    print *, "B(7) after copy back:", B(7)
    print *, "C(7) after copy back:", C(7)
    print *, "D(7) after copy back:", D(7)
    print *, "E(7) after copy back:", E(7)

    ierr = omp_target_disassociate_ptr(c_loc(A(1)), dev)
    call omp_target_free(dA_raw, dev)
    deallocate(A)

    ierr = omp_target_disassociate_ptr(c_loc(B(1)), dev)
    call omp_target_free(dB_raw, dev)
    deallocate(B)

    ierr = omp_target_disassociate_ptr(c_loc(C(1)), dev)
    call omp_target_free(dC_raw, dev)
    deallocate(C)

    ierr = omp_target_disassociate_ptr(c_loc(D(1)), dev)
    call omp_target_free(dD_raw, dev)
    deallocate(D)

    ierr = omp_target_disassociate_ptr(c_loc(E(1)), dev)
    call omp_target_free(dE_raw, dev)
    deallocate(E)

end program test_memcpy_nvfortran


