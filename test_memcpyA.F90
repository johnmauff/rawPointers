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

    ! Convert to a Fortran pointer
    call c_f_pointer(dA_raw, dA, [N])
    call c_f_pointer(dB_raw, dB, [N])
    call c_f_pointer(dC_raw, dC, [N])
    call c_f_pointer(dD_raw, dD, [N])
    call c_f_pointer(dE_raw, dE, [N])

    ! Host -> device memcpy
    ierr = omp_target_memcpy(  dA_raw,     &  ! dst
                               c_loc(A(1)), &  ! src
                               bytes, 0_c_size_t, 0_c_size_t,    & ! offsets
                               dev, host )      ! devices
    ierr = omp_target_memcpy(  dB_raw,     &  ! dst
                               c_loc(B(1)), &  ! src
                               bytes, 0_c_size_t, 0_c_size_t,    & ! offsets
                               dev, host )      ! devices
    ierr = omp_target_memcpy(  dC_raw,     &  ! dst
                               c_loc(C(1)), &  ! src
                               bytes, 0_c_size_t, 0_c_size_t,    & ! offsets
                               dev, host )      ! devices
    ierr = omp_target_memcpy(  dD_raw,     &  ! dst
                               c_loc(D(1)), &  ! src
                               bytes, 0_c_size_t, 0_c_size_t,    & ! offsets
                               dev, host )      ! devices
    ierr = omp_target_memcpy(  dE_raw,     &  ! dst
                               c_loc(E(1)), &  ! src
                               bytes, 0_c_size_t, 0_c_size_t,    & ! offsets
                               dev, host )      ! devices

    if (ierr /= 0) print *, "Memcpy failed!"


    print *,'Loop A'
    !$acc parallel loop 
    do i = 1, N
        dA(i) = 10. + dA(i)
    end do

    print *,'Loop B'
    !$acc parallel loop deviceptr(dB)
    do i = 1, N
        dB(i) = 20. + dB(i)
    end do

    print *,'Loop C'
    !$omp target teams distribute parallel do
    do i = 1, N
        dC(i) = 30. + dC(i)
    end do

    print *,'Loop D'
    !$omp target teams distribute parallel do is_device_ptr(dD)
    do i = 1, N
        dD(i) = 40. + dD(i)
    end do

    print *,'Loop E'
    do concurrent(i=1:N)
        dE(i) = 50. + dE(i)
    enddo

    print *, "A(7) before copy back:", A(7)
    print *, "B(7) before copy back:", B(7)
    print *, "C(7) before copy back:", C(7)
    print *, "D(7) before copy back:", D(7)
    print *, "E(7) before copy back:", E(7)

    ! Device -> host memcpy
    ierr = omp_target_memcpy(  c_loc(A(1)), &
                               dA_raw,      &
                               bytes, 0_c_size_t, 0_c_size_t, &
                               host, dev )
    ierr = omp_target_memcpy(  c_loc(B(1)), &
                               dB_raw,      &
                               bytes, 0_c_size_t, 0_c_size_t, &
                               host, dev )
    ierr = omp_target_memcpy(  c_loc(C(1)), &
                               dC_raw,      &
                               bytes, 0_c_size_t, 0_c_size_t, &
                               host, dev )
    ierr = omp_target_memcpy(  c_loc(D(1)), &
                               dD_raw,      &
                               bytes, 0_c_size_t, 0_c_size_t, &
                               host, dev )
    ierr = omp_target_memcpy(  c_loc(E(1)), &
                               dE_raw,      &
                               bytes, 0_c_size_t, 0_c_size_t, &
                               host, dev )

    print *, "A(7) after copy back:", A(7)
    print *, "B(7) after copy back:", B(7)
    print *, "C(7) after copy back:", C(7)
    print *, "D(7) after copy back:", D(7)
    print *, "E(7) after copy back:", E(7)

    call omp_target_free(dA_raw, dev)
    deallocate(A)

    call omp_target_free(dB_raw, dev)
    deallocate(B)

    call omp_target_free(dC_raw, dev)
    deallocate(C)

    call omp_target_free(dD_raw, dev)
    deallocate(D)

    call omp_target_free(dE_raw, dev)
    deallocate(E)

end program test_memcpy_nvfortran


