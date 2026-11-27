package com.example.neuralnetwork.exception;

/**
 * Levee lorsqu'une operation est interdite dans l'etat courant du reseau, ou
 * lorsqu'une transition d'etat est incoherente.
 */
public class InvalidNetworkStateException extends NeuralNetworkException {

    public InvalidNetworkStateException(String message) {
        super(message);
    }
}
