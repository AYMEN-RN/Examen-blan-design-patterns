package com.example.neuralnetwork.exception;

/**
 * Levee lorsqu'une methode {@code @Secured} est appelee sans utilisateur
 * authentifie dans le {@code SecurityContextHolder}.
 */
public class AuthenticationRequiredException extends NeuralNetworkException {

    public AuthenticationRequiredException(String message) {
        super(message);
    }
}
