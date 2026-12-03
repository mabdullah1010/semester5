;***************************** evaluate-ind **************************
; Evaluates and returns the fitness of the input individual.  
; Returns the fitness of the ind

(define int-target-list '(10 25 42 7 99 150 200 64))

; 1. Learn to have all integers as large as possible (8-bit max is 255)
(define GAevaluate-largest
  (lambda (ind)
    (let ((s (apply + ind)))
      (* s s s))))

; 2. Learn to have all integers equally divisible by 10 (mod 10 = 0)
(define GAevaluate-div10
  (lambda (ind)
    (apply +
      (map (lambda (x)
             (let ((r (modulo x 10)))
               (if (= r 0)
                 25
               ;else
                 (- 10 (min r (- 10 r))))))
           ind))))

; Helper for Test 3: sum of absolute differences from int-target-list
(define GAtarget-error
  (lambda (ind targets)
    (if (or (null? ind) (null? targets))
      0
    ;else
      (+ (abs (- (car ind) (car targets)))
         (GAtarget-error (cdr ind) (cdr targets))))))

; 3. Learn any set of integers specified in int-target-list
(define GAevaluate-target
  (lambda (ind)
    (let ((denom (+ 1 (GAtarget-error ind int-target-list))))
      (/ 10000.0 (* denom denom)))))

; Default active evaluation function
(define GAevaluate-ind GAevaluate-largest)