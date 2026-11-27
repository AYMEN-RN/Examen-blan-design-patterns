package com.example.neuralnetwork.exception;

/**
 * Levee lorsqu'un utilisateur authentifie ne possede aucun des roles exiges
 * par une methode {@code @Secured}.
 */
public class AccessDeniedException extends NeuralNetworkException {

    public AccessDeniedException(String message) {
        super(message);
    }
}
