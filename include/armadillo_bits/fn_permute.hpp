// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2008-2016 Conrad Sanderson (https://conradsanderson.id.au)
// Copyright 2008-2016 National ICT Australia (NICTA)
// 
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// https://www.apache.org/licenses/LICENSE-2.0
// 
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ------------------------------------------------------------------------


//! \addtogroup fn_permute
//! @{



template<typename T1, typename T2>
arma_warn_unused
inline
Cube<typename T1::elem_type>
permute(const BaseCube<typename T1::elem_type, T1>& expr, const Base<uword,T2>& order_expr)
  {
  arma_debug_sigprint();
  
  typedef typename T1::elem_type eT;
  
  const unwrap_cube<T1> UA(expr.get_ref());
  const Cube<eT>&   X = UA.M;
  
  const plain_unwrap<T2>    UB(order_expr.get_ref());
  const Mat<uword>& order = UB.M;
  
  arma_conform_check( (order.n_elem != 3), "permute(): vector 'order' must have exactly 3 elements" );
  
  const uword d0 = order[0];
  const uword d1 = order[1];
  const uword d2 = order[2];
  
  podarray<uword> dim_used(3);
  
  dim_used[0] = 0;
  dim_used[1] = 0;
  dim_used[2] = 0;
  
  bool order_ok = true;
  
  if( (d0 > 2) || (dim_used[d0] != 0) )  { order_ok = false; } else { dim_used[d0] = 1; }; 
  if( (d1 > 2) || (dim_used[d1] != 0) )  { order_ok = false; } else { dim_used[d1] = 1; }; 
  if( (d2 > 2) || (dim_used[d2] != 0) )  { order_ok = false; } else { dim_used[d2] = 1; }; 
  
  arma_check( (order_ok == false), "permute(): vector 'order' must be a permutation of {0, 1, 2}" );
  
  const uword X_nr = X.n_rows;
  const uword X_nc = X.n_cols;
  const uword X_ns = X.n_slices;

  const uword Y_nr = (d0 == 0) ? X_nr : ((d0 == 1) ? X_nc : X_ns);
  const uword Y_nc = (d1 == 0) ? X_nr : ((d1 == 1) ? X_nc : X_ns);
  const uword Y_ns = (d2 == 0) ? X_nr : ((d2 == 1) ? X_nc : X_ns);
  
  Cube<eT> Y(Y_nr, Y_nc, Y_ns, arma_nozeros_indicator());
  
  // read/write preferences:
  // (a) sequential read and sequential write
  // (b) sequential read and scattered  write
  
  // order = {0,1,2} -> identity
  // order = {0,2,1} -> swap columns/slices
  // order = {1,0,2} -> transpose each slice
  // order = {1,2,0} -> cyclic permutation
  // order = {2,0,1} -> cyclic permutation
  // order = {2,1,0} -> reverse/transpose-style permutation
  
  if(Y.is_empty() == false)
    {
    if( (d0 == 0) && (d1 == 1) && (d2 == 2) )
      {
      arma_debug_print("order = {0,1,2}");
      
      Y = X;
      }
    else
    if( (d0 == 0) && (d1 == 2) && (d2 == 1) )
      {
      arma_debug_print("order = {0,2,1}");
      
      // for(uword s=0; s < X_ns; ++s)
      // for(uword c=0; c < X_nc; ++c)
      //   {
      //   Y.slice(c).col(s) = X.slice(s).col(c);
      //   }
      
      for(uword s=0; s < X_ns; ++s)
        {
        const Mat<eT> X_slice_s(const_cast<eT*>(X.slice_memptr(s)), X_nr, X_nc, false, true);
        
        for(uword c=0; c < X_nc; ++c)
          {
          Mat<eT> Y_slice_c(Y.slice_memptr(c), Y_nr, Y_nc, false, true);
          
          arrayops::copy(Y_slice_c.colptr(s), X_slice_s.colptr(c), X_nr);
          }
        }
      }
    else
    if( (d0 == 1) && (d1 == 0) && (d2 == 2) )
      {
      arma_debug_print("order = {1,0,2}");
      
      // for(uword s=0; s < X_ns; ++s)
      //   {
      //   Y.slice(s) = X.slice(s).st();
      //   }
      
      for(uword s=0; s < X_ns; ++s)
        {
        const Mat<eT> X_slice_s(const_cast<eT*>(X.slice_memptr(s)), X_nr, X_nc, false, true);
              Mat<eT> Y_slice_s(                Y.slice_memptr(s) , Y_nr, Y_nc, false, true);
        
        op_strans::apply_mat_noalias(Y_slice_s, X_slice_s);
        }
      }
    else
    if( (d0 == 1) && (d1 == 2) && (d2 == 0) )
      {
      arma_debug_print("order = {1,2,0}");
      
      for(uword s=0; s < X_ns; ++s)
      for(uword c=0; c < X_nc; ++c)
      for(uword r=0; r < X_nr; ++r)
        {
        // better-than-nothing implementation
        
        Y.at(c, s, r) = X.at(r, c, s);
        }
      }
    else
    if( (d0 == 2) && (d1 == 0) && (d2 == 1) )
      {
      arma_debug_print("order = {2,0,1}");
      
      for(uword s=0; s < X_ns; ++s)
      for(uword c=0; c < X_nc; ++c)
      for(uword r=0; r < X_nr; ++r)
        {
        // better-than-nothing implementation
        
        Y.at(s, r, c) = X.at(r, c, s);
        }
      }
    else
    if( (d0 == 2) && (d1 == 1) && (d2 == 0) )
      {
      arma_debug_print("order = {2,1,0}");
      
      for(uword s=0; s < X_ns; ++s)
      for(uword c=0; c < X_nc; ++c)
      for(uword r=0; r < X_nr; ++r)
        {
        // better-than-nothing implementation
        
        Y.at(s, c, r) = X.at(r, c, s);
        }
      }
    else
      {
      arma_stop_logic_error("permute(): unknown permutation");
      }
    }
  
  return Y;
  }



//! @}
